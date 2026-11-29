import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, update_bn

from dlshogi.common import *
from dlshogi.network.policy_value_network import policy_value_network, compile_model
from dlshogi.optim import build_optimizer
from dlshogi import serializers
from dlshogi.data_loader import Hcpe3DataLoader
from dlshogi.data_loader import DataLoader
from dlshogi.value_loss import weighted_value_losses, positive_denominator
from dlshogi import cppshogi


import argparse
import random
import sys
import os
import re
import importlib
import math

import logging

def resolve_spec(spec, default_module, names=None):
    """Resolve a CLI expression using train.py globals and explicitly supplied names."""
    if not spec.endswith(')'):
        spec += '()'
    name, arguments = spec.split('(', 1)
    kwargs = eval(f'dict({arguments[:-1]})', globals(), dict(names or {}))
    if '.' in name:
        module_name, name = name.rsplit('.', 1)
        default_module = importlib.import_module(module_name)
    return getattr(default_module, name), kwargs

def warmup_lr(start, end, index, updates):
    fraction = index / (updates - 1) if updates > 1 else 1.0
    return start + (end - start) * fraction

def main(*argv):
    parser = argparse.ArgumentParser(description='Train policy value network')
    parser.add_argument('train_data', type=str, nargs='+', help='training data file')
    parser.add_argument('test_data', type=str, help='test data file')
    parser.add_argument('--batchsize', '-b', type=int, default=1024, help='Number of positions in each mini-batch')
    parser.add_argument('--testbatchsize', type=int, default=1024, help='Number of positions in each test mini-batch')
    parser.add_argument('--batches-per-update', type=int, default=1, help='Number of mini-batches to process before each optimizer step')
    parser.add_argument('--epoch', '-e', type=int, default=1, help='Number of epoch times')
    parser.add_argument('--network', default='resnet10_swish', help='network type')
    parser.add_argument('--checkpoint', default='checkpoint-{epoch:03}.pth', help='checkpoint file name')
    parser.add_argument('--resume', '-r', default='', help='Resume from snapshot')
    parser.add_argument('--reset_optimizer', action='store_true')
    parser.add_argument('--model', type=str, help='model file name')
    parser.add_argument('--initmodel', '-m', default='', help='Initialize the model from given file (for compatibility)')
    parser.add_argument('--log', help='log file path')
    parser.add_argument('--optimizer', default='SGD(momentum=0.9,nesterov=True)', help='optimizer')
    parser.add_argument('--param_optimizer', action='append', default=[], metavar='TAG=OPTIMIZER')
    parser.add_argument('--activation-checkpoint', action='store_true', help='Recompute exp__by blocks during backward to reduce GPU memory')
    parser.add_argument('--lr', type=float, default=0.01, help='learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.0001, help='weight decay rate')
    parser.add_argument('--lr-warmup', type=float, nargs='?', const=1e-7,
                        help='Initial LR for first-epoch warmup (bare flag: 1e-7; omitted: disabled)')
    parser.add_argument('--lr-warmup-end', type=float, help='End LR for this invocation warmup (defaults to --lr)')
    parser.add_argument('--lr_scheduler', help='learning rate scheduler')
    parser.add_argument('--scheduler_step_mode', type=str, default='epoch', choices=['epoch', 'step'], help='Scheduler step mode: epoch or step')
    parser.add_argument('--reset_scheduler', action='store_true')
    parser.add_argument('--clip_grad_max_norm', type=float, default=10.0, help='max norm of the gradients')
    parser.add_argument('--use_critic', action='store_true')
    parser.add_argument('--beta', type=float, help='entropy regularization coeff')
    parser.add_argument('--val_lambda', type=float, default=0.333, help='regularization factor')
    parser.add_argument('--value-loss-min-weight', type=float, default=1.0,
                        help='Value loss weight at teacher probabilities 0 and 1 (0 to 1; center weight is 1).')
    parser.add_argument('--val_lambda_decay_epoch', type=int, help='Number of total epochs to decay val_lambda to 0')
    parser.add_argument('--gpu', '-g', type=int, default=0, help='GPU ID')
    parser.add_argument('--eval_interval', type=int, default=1000, help='evaluation interval')
    parser.add_argument('--use_swa', action='store_true')
    parser.add_argument('--swa_start_epoch', type=int, default=1)
    parser.add_argument('--swa_freq', type=int, default=250)
    parser.add_argument('--swa_n_avr', type=int, default=10)
    parser.add_argument('--use_amp', action='store_true', help='Use automatic mixed precision')
    parser.add_argument('--amp_dtype', type=str, default='float16', choices=['float16', 'bfloat16'], help='Data type for automatic mixed precision')
    parser.add_argument('--use_compile', action='store_true', help='Use torch.compile')
    parser.add_argument('--compile_backend', type=str, help='Backend for torch.compile')
    parser.add_argument('--compile_mode', type=str, help='Mode for torch.compile')
    parser.add_argument('--compile_fullgraph', action='store_true', help='Use fullgraph=True for torch.compile')
    parser.add_argument('--compile_dynamic', action='store_true', help='Use dynamic=True for torch.compile')
    parser.add_argument('--use_average', action='store_true')
    parser.add_argument('--use_evalfix', action='store_true')
    parser.add_argument('--evalfix-a', type=float,
                        help='Fixed positive score-to-value coefficient; overrides automatic evalfix fitting.')
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--policy-mix', type=float, default=1.0,
                        help='Weight of the visit distribution versus the selected-move target (0 to 1).')
    parser.add_argument('--patch', type=str, help='Overwrite with the hcpe')
    parser.add_argument('--cache', type=str, help='training data cache file')
    args = parser.parse_args(argv)
    if args.evalfix_a is not None:
        if not math.isfinite(args.evalfix_a) or args.evalfix_a <= 0:
            parser.error('--evalfix-a must be finite and > 0')
        if args.cache or args.patch:
            parser.error('--evalfix-a cannot be combined with --cache or --patch')
    if not 0.0 <= args.value_loss_min_weight <= 1.0:
        parser.error('--value-loss-min-weight must be between 0 and 1')
    if (args.value_loss_min_weight != 1.0 and args.batches_per_update > 1
            and not hasattr(cppshogi, 'hcpe3_value_weight_mean')):
        parser.error('Rebuild the dlshogi extension: python setup.py build_ext --inplace --force '
                     '(required for weighted value loss with gradient accumulation)')
    if not 0.0 <= args.policy_mix <= 1.0:
        parser.error('--policy-mix must be between 0 and 1')
    if args.cache and args.policy_mix != 1.0:
        parser.error('--policy-mix other than 1 cannot be used with --cache')
    if args.batches_per_update < 1:
        parser.error('--batches-per-update must be greater than or equal to 1')

    if args.log:
        logging.basicConfig(format='%(asctime)s\t%(levelname)s\t%(message)s', datefmt='%Y/%m/%d %H:%M:%S', filename=args.log, level=logging.DEBUG)
    else:
        logging.basicConfig(format='%(asctime)s\t%(levelname)s\t%(message)s', datefmt='%Y/%m/%d %H:%M:%S', stream=sys.stdout, level=logging.DEBUG)
    logging.info('network {}'.format(args.network))
    logging.info('batchsize={}'.format(args.batchsize))
    if args.batches_per_update > 1:
        logging.info('batches_per_update={}, effective_batchsize={}'.format(args.batches_per_update, args.batchsize * args.batches_per_update))
    logging.info('lr={}'.format(args.lr))
    logging.info('weight_decay={}'.format(args.weight_decay))
    if args.lr_warmup is not None and (not math.isfinite(args.lr_warmup)
                                       or not math.isfinite(args.lr)
                                       or not 0 <= args.lr_warmup <= args.lr):
        parser.error('--lr-warmup requires 0 <= lr-warmup <= lr (finite)')
    if args.lr_warmup_end is not None and (args.lr_warmup is None or not math.isfinite(args.lr_warmup_end)
                                           or not args.lr_warmup <= args.lr_warmup_end <= args.lr):
        parser.error('--lr-warmup-end requires lr-warmup <= lr-warmup-end <= lr')
    if args.lr_scheduler:
        logging.info('lr_scheduler {}'.format(args.lr_scheduler))
    if args.use_critic:
        logging.info('use critic')
    if args.beta:
        logging.info('entropy regularization coeff={}'.format(args.beta))
    logging.info('val_lambda={}'.format(args.val_lambda))
    logging.info('value_loss_min_weight={}'.format(args.value_loss_min_weight))
    val_lambda = args.val_lambda

    if args.gpu >= 0:
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cpu")

    model = policy_value_network(args.network)
    if args.activation_checkpoint:
        if args.use_compile:
            parser.error('--activation-checkpoint cannot currently be combined with --use_compile')
        if not hasattr(model, 'activation_checkpoint'):
            parser.error('--activation-checkpoint is supported for exp__by models only')
        model.activation_checkpoint = True
    model.to(device)

    def create_optimizer(spec, params):
        optimizer_class, optimizer_args = resolve_spec(spec, optim)

        # lr / weight_decay written in the spec take precedence over --lr / --weight_decay
        optimizer_args.setdefault("lr", args.lr)
        if args.weight_decay >= 0:
            optimizer_args.setdefault("weight_decay", args.weight_decay)

        optimizer = optimizer_class(params, **optimizer_args)
        if not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError(f"Invalid optimizer type: {type(optimizer)}. Must be a subclass of torch.optim.Optimizer")
        return optimizer

    routes = {}
    for route in args.param_optimizer:
        tag, _, spec = route.partition('=')
        if not tag.isidentifier() or not spec:
            parser.error(f'--param_optimizer must be TAG=OPTIMIZER: {route}')
        if tag in routes:
            parser.error(f'--param_optimizer: duplicate tag {tag}')
        routes[tag] = spec
    optimizer = build_optimizer(model, create_optimizer, args.optimizer, routes)

    def create_scheduler(scheduler_str, optimizer):
        scheduler_class, scheduler_args = resolve_spec(
            scheduler_str, optim.lr_scheduler, {"optimizer": optimizer}
        )

        scheduler = scheduler_class(optimizer, **scheduler_args)
        if not isinstance(scheduler, torch.optim.lr_scheduler.LRScheduler):
            raise TypeError(f"Invalid scheduler type: {type(scheduler)}. Must be a subclass of torch.optim.lr_scheduler.LRScheduler")
        return scheduler

    if args.lr_scheduler:
        scheduler = create_scheduler(args.lr_scheduler, optimizer)
    if args.use_swa:
        logging.info(f'use swa(swa_start_epoch={args.swa_start_epoch}, swa_freq={args.swa_freq}, swa_n_avr={args.swa_n_avr})')
        ema_a = args.swa_n_avr / (args.swa_n_avr + 1)
        ema_b = 1 / (args.swa_n_avr + 1)
        ema_avg = lambda averaged_model_parameter, model_parameter, num_averaged : ema_a * averaged_model_parameter + ema_b * model_parameter
        swa_model = AveragedModel(model, avg_fn=ema_avg)
        swa_freq_updates = max(1, math.ceil(args.swa_freq / args.batches_per_update))
        if args.batches_per_update > 1:
            logging.info(f'swa update frequency with gradient accumulation: every {swa_freq_updates} optimizer updates')
    def cross_entropy_loss_with_soft_target(pred, soft_targets):
        return torch.sum(-soft_targets * F.log_softmax(pred, dim=1), 1)
    cross_entropy_loss = torch.nn.CrossEntropyLoss(reduction='none')
    bce_with_logits_loss = torch.nn.BCEWithLogitsLoss()
    if args.use_amp:
        logging.info(f'use amp dtype={args.amp_dtype}')
    amp_dtype = torch.bfloat16 if args.amp_dtype == 'bfloat16' else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=args.use_amp)

    if args.evalfix_a is not None:
        logging.info('use evalfix a={} (fixed)'.format(args.evalfix_a))
    elif args.use_evalfix:
        logging.info('use evalfix')
    logging.info('temperature={}'.format(args.temperature))
    logging.info('policy_mix={}'.format(args.policy_mix))

    # Init/Resume
    if args.initmodel:
        # for compatibility
        logging.info('Loading the model from {}'.format(args.initmodel))
        serializers.load_npz(args.initmodel, model)
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        epoch = checkpoint['epoch']
        t = checkpoint['t']
        if 'model' in checkpoint:
            logging.info('Loading the checkpoint from {}'.format(args.resume))
            model.load_state_dict(checkpoint['model'])
            if args.use_swa:
                if 'swa_model' in checkpoint:
                    swa_model.load_state_dict(checkpoint['swa_model'])
                else:
                    # swa_modelはresume前のmodelで構築されているため、checkpointにSWA状態が
                    # ない場合はresume後のmodelで初期化し直す。これをしないとswa_start_epoch
                    # 到達時に初期modelと学習済みmodelが混ざり、policy/valueが壊れる。
                    swa_model.module.load_state_dict(model.state_dict())
            if not args.reset_optimizer:
                # Each group's configured lr (--lr or an lr written in the optimizer spec)
                configured = [(group['lr'], group.get('weight_decay')) for group in optimizer.param_groups]
                optimizer.load_state_dict(checkpoint['optimizer'])
                if not args.lr_scheduler:
                    for param_group, (lr, weight_decay) in zip(optimizer.param_groups, configured):
                        param_group['lr'] = lr
                        if args.weight_decay >= 0:
                            param_group['weight_decay'] = weight_decay
            if args.use_amp and 'scaler' in checkpoint:
                scaler.load_state_dict(checkpoint['scaler'])
            if args.lr_scheduler and not args.reset_scheduler and 'scheduler' in checkpoint:
                scheduler.load_state_dict(checkpoint['scheduler'])
        else:
            # for compatibility
            logging.info('Loading the optimizer state from {}'.format(args.resume))
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if args.use_amp and 'scaler_state_dict' in checkpoint:
                scaler.load_state_dict(checkpoint['scaler_state_dict'])
    else:
        epoch = 0
        t = 0

    compiled_model = model
    compile_uses_cudagraphs = False
    if args.use_compile:
        if not hasattr(torch, 'compile'):
            raise RuntimeError('torch.compile is not available. Please use PyTorch 2.0 or later.')

        compile_kwargs = {}
        compile_backend = args.compile_backend
        if compile_backend is None and os.name == 'nt':
            compile_backend = 'aot_eager'
        if compile_backend:
            compile_kwargs['backend'] = compile_backend
        compile_mode = args.compile_mode
        compile_options = None
        if (
            args.batches_per_update > 1
            and compile_backend == 'inductor'
            and compile_mode in ('reduce-overhead', 'max-autotune')
        ):
            if compile_mode == 'max-autotune':
                logging.warning(
                    'torch.compile mode=max-autotune uses CUDA Graphs, '
                    'which is incompatible with --batches-per-update > 1; '
                    'using mode=max-autotune-no-cudagraphs instead'
                )
                compile_mode = 'max-autotune-no-cudagraphs'
            else:
                logging.warning(
                    'torch.compile mode=reduce-overhead uses CUDA Graphs, '
                    'which is incompatible with --batches-per-update > 1; '
                    'disabling CUDA Graphs for this run'
                )
                compile_mode = None
                compile_options = {'triton.cudagraphs': False}
        if compile_mode:
            compile_kwargs['mode'] = compile_mode
        if compile_options:
            compile_kwargs['options'] = compile_options
        if args.compile_fullgraph:
            compile_kwargs['fullgraph'] = True
        if args.compile_dynamic:
            compile_kwargs['dynamic'] = True
        compile_uses_cudagraphs = (
            compile_backend == 'inductor'
            and compile_mode in ('reduce-overhead', 'max-autotune')
        )

        for module in model.modules():
            hook = getattr(module, 'set_compile_backend', None)
            if hook is not None:
                hook(compile_backend or 'inductor')
        logging.info('use torch.compile({})'.format(', '.join(f'{key}={value}' for key, value in compile_kwargs.items())))
        compiled_model = torch.compile(model, **compile_kwargs)

    cudagraph_mark_step_begin = None
    if compile_uses_cudagraphs and hasattr(torch, 'compiler'):
        cudagraph_mark_step_begin = getattr(torch.compiler, 'cudagraph_mark_step_begin', None)
        if cudagraph_mark_step_begin:
            logging.info('torch.compile cudagraph step marker enabled')

    def forward_model(x1, x2):
        if cudagraph_mark_step_begin:
            cudagraph_mark_step_begin()
        return compiled_model(x1, x2)

    logging.info('optimizer {}'.format(re.sub(' +', ' ', str(optimizer).replace('\n', ''))))

    logging.info('Reading training data')
    train_len, actual_len = Hcpe3DataLoader.load_files(args.train_data, args.use_average, args.use_evalfix, args.temperature, args.patch, args.cache, policy_mix=args.policy_mix, evalfix_a=args.evalfix_a)
    train_data = np.arange(train_len, dtype=np.uint64)
    logging.info('Reading test data')
    test_data = np.fromfile(args.test_data, dtype=HuffmanCodedPosAndEval)

    if args.use_average:
        logging.info('train position num before preprocessing = {}'.format(actual_len))
    logging.info('train position num = {}'.format(len(train_data)))
    logging.info('test position num = {}'.format(len(test_data)))

    train_dataloader = Hcpe3DataLoader(train_data, args.batchsize, device, shuffle=True)
    test_dataloader = DataLoader(test_data, args.testbatchsize, device)

    # for BN update
    def hcpe_loader(data, batchsize):
        for x1, x2, t1, t2, value in Hcpe3DataLoader(data, batchsize, device):
            yield { 'x1':x1, 'x2':x2 }

    def update_batch_normalization(bn_model):
        forward_ = bn_model.forward
        bn_model.forward = lambda x : forward_(**x)
        try:
            with torch.cuda.amp.autocast(enabled=args.use_amp, dtype=amp_dtype):
                update_bn(hcpe_loader(train_data, args.batchsize), bn_model)
        finally:
            del bn_model.forward

    def accuracy(y, t):
        return (torch.max(y, 1)[1] == t).sum().item() / len(t)

    def binary_accuracy(y, t):
        pred = y >= 0
        truth = t >= 0.5
        return pred.eq(truth).sum().item() / len(t)

    def test(eval_model):
        steps = 0
        sum_test_loss1 = 0
        sum_test_loss2 = 0
        sum_test_loss3 = 0
        sum_test_loss = 0
        sum_test_accuracy1 = 0
        sum_test_accuracy2 = 0
        sum_test_entropy1 = 0
        sum_test_entropy2 = 0
        eval_model.eval()
        with torch.no_grad():
            for x1, x2, t1, t2, value in test_dataloader:
                if eval_model is compiled_model:
                    y1, y2 = forward_model(x1, x2)
                else:
                    y1, y2 = eval_model(x1, x2)

                steps += 1
                loss1 = cross_entropy_loss(y1, t1).mean()
                loss2 = bce_with_logits_loss(y2, t2)
                loss3 = bce_with_logits_loss(y2, value)
                loss = loss1 + (1 - val_lambda) * loss2 + val_lambda * loss3
                sum_test_loss1 += loss1.item()
                sum_test_loss2 += loss2.item()
                sum_test_loss3 += loss3.item()
                sum_test_loss += loss.item()
                sum_test_accuracy1 += accuracy(y1, t1)
                sum_test_accuracy2 += binary_accuracy(y2, t2)

                entropy1 = (- F.softmax(y1, dim=1) * F.log_softmax(y1, dim=1)).sum(dim=1)
                sum_test_entropy1 += entropy1.mean().item()

                p2 = y2.sigmoid()
                #entropy2 = -(p2 * F.log(p2) + (1 - p2) * F.log(1 - p2))
                log1p_ey2 = F.softplus(y2)
                entropy2 = -(p2 * (y2 - log1p_ey2) + (1 - p2) * -log1p_ey2)
                sum_test_entropy2 +=entropy2.mean().item()

        return (sum_test_loss1 / steps,
                sum_test_loss2 / steps,
                sum_test_loss3 / steps,
                sum_test_loss / steps,
                sum_test_accuracy1 / steps,
                sum_test_accuracy2 / steps,
                sum_test_entropy1 / steps,
                sum_test_entropy2 / steps)

    def save_checkpoint():
        path = args.checkpoint.format(**{'epoch':epoch, 'step':t})
        logging.info('Saving the checkpoint to {}'.format(path))
        checkpoint = {
            'epoch': epoch,
            't': t,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scaler': scaler.state_dict()}
        if args.use_swa and epoch >= args.swa_start_epoch:
            checkpoint['swa_model'] = swa_model.state_dict()
        if args.lr_scheduler:
            checkpoint['scheduler'] = scheduler.state_dict()

        torch.save(checkpoint, path)

    # train
    steps = 0
    sum_loss1 = 0
    sum_loss2 = 0
    sum_loss3 = 0
    sum_loss = 0
    eval_interval = args.eval_interval
    for e in range(args.epoch):
        warming_up = args.lr_warmup is not None and e == 0
        warmup_end = args.lr if args.lr_warmup_end is None else args.lr_warmup_end
        warmup_index = 0
        if warming_up:
            batch_count = len(train_data) // args.batchsize
            warmup_updates = (batch_count + args.batches_per_update - 1) // args.batches_per_update
            if warmup_updates == 0:
                raise ValueError('LR warmup requires at least one full mini-batch')
            logging.info('lr warmup start=%s end=%s updates=%s',
                         args.lr_warmup, warmup_end, warmup_updates)
            for group in optimizer.param_groups:
                group['lr'] = warmup_lr(args.lr_warmup, warmup_end, 0, warmup_updates)

        def apply_warmup_lr():
            nonlocal warmup_index
            lr = warmup_lr(args.lr_warmup, warmup_end, warmup_index, warmup_updates)
            for group in optimizer.param_groups:
                group['lr'] = lr
            warmup_index += 1

        if args.lr_scheduler:
            logging.info('lr_scheduler lr={}'.format(optimizer.param_groups[0]['lr']))
        if args.val_lambda_decay_epoch:
            # update val_lambda
            val_lambda = max(
                0,
                args.val_lambda * (1 - epoch / args.val_lambda_decay_epoch)
            )
            logging.info('update val_lambda={}'.format(val_lambda))
        epoch += 1
        steps_epoch = 0
        sum_loss1_epoch = 0
        sum_loss2_epoch = 0
        sum_loss3_epoch = 0
        sum_loss_epoch = 0
        if args.batches_per_update == 1:
            for x1, x2, t1, t2, value in train_dataloader:
                t += 1
                steps += 1
                with torch.cuda.amp.autocast(enabled=args.use_amp, dtype=amp_dtype):
                    compiled_model.train()

                    y1, y2 = forward_model(x1, x2)

                    model.zero_grad()
                    loss1 = cross_entropy_loss_with_soft_target(y1, t1)
                    if args.use_critic:
                        z = t2.view(-1) - value.view(-1) + 0.5
                        loss1 = (loss1 * z).mean()
                    else:
                        loss1 = loss1.mean()
                    if args.beta:
                        loss1 += args.beta * (F.softmax(y1, dim=1) * F.log_softmax(y1, dim=1)).sum(dim=1).mean()
                    if args.value_loss_min_weight == 1.0:
                        loss2 = bce_with_logits_loss(y2, t2)
                        loss3 = bce_with_logits_loss(y2, value)
                    else:
                        loss2, loss3, weight = weighted_value_losses(y2, t2, value, args.value_loss_min_weight)
                        denominator = positive_denominator(weight)
                        loss2 = loss2 / denominator
                        loss3 = loss3 / denominator
                    loss = loss1 + (1 - val_lambda) * loss2 + val_lambda * loss3

                scaler.scale(loss).backward()
                if args.clip_grad_max_norm:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad_max_norm)
                if warming_up:
                    apply_warmup_lr()
                scaler.step(optimizer)
                scaler.update()

                if args.use_swa and epoch >= args.swa_start_epoch and t % args.swa_freq == 0:
                    swa_model.update_parameters(model)

                sum_loss1 += loss1.item()
                sum_loss2 += loss2.item()
                sum_loss3 += loss3.item()
                sum_loss += loss.item()

                # print train loss
                if t % eval_interval == 0:
                    compiled_model.eval()

                    x1, x2, t1, t2, value = test_dataloader.sample()
                    with torch.no_grad():
                        y1, y2 = forward_model(x1, x2)

                        loss1 = cross_entropy_loss(y1, t1).mean()
                        loss2 = bce_with_logits_loss(y2, t2)
                        loss3 = bce_with_logits_loss(y2, value)
                        loss = loss1 + (1 - val_lambda) * loss2 + val_lambda * loss3

                        logging.info('epoch = {}, steps = {}, train loss = {:.07f}, {:.07f}, {:.07f}, {:.07f}, test loss = {:.07f}, {:.07f}, {:.07f}, {:.07f}, test accuracy = {:.07f}, {:.07f}'.format(
                            epoch, t,
                            sum_loss1 / steps, sum_loss2 / steps, sum_loss3 / steps, sum_loss / steps,
                            loss1.item(), loss2.item(), loss3.item(), loss.item(),
                            accuracy(y1, t1), binary_accuracy(y2, t2)))

                    steps_epoch += steps
                    sum_loss1_epoch += sum_loss1
                    sum_loss2_epoch += sum_loss2
                    sum_loss3_epoch += sum_loss3
                    sum_loss_epoch += sum_loss

                    steps = 0
                    sum_loss1 = 0
                    sum_loss2 = 0
                    sum_loss3 = 0
                    sum_loss = 0

                if args.lr_scheduler and args.scheduler_step_mode == 'step' and not warming_up:
                    scheduler.step()
        else:
            train_batch_count = len(train_data) // args.batchsize
            micro_batches = 0
            accum_count = 0
            accum_target = 0
            accum_loss1 = 0
            accum_loss2 = 0
            accum_loss3 = 0
            accum_loss = 0
            for x1, x2, t1, t2, value in train_dataloader:
                if accum_count == 0:
                    model.zero_grad()
                    accum_target = min(args.batches_per_update, train_batch_count - micro_batches)
                    if args.value_loss_min_weight != 1.0:
                        value_weight_mean = train_dataloader.value_weight_mean(
                            micro_batches * args.batchsize, accum_target * args.batchsize,
                            args.value_loss_min_weight)
                        value_weight_mean = value_weight_mean if value_weight_mean > 0 else 1.0
                    accum_loss1 = 0
                    accum_loss2 = 0
                    accum_loss3 = 0
                    accum_loss = 0

                micro_batches += 1
                accum_count += 1
                with torch.cuda.amp.autocast(enabled=args.use_amp, dtype=amp_dtype):
                    compiled_model.train()

                    y1, y2 = forward_model(x1, x2)

                    loss1 = cross_entropy_loss_with_soft_target(y1, t1)
                    if args.use_critic:
                        z = t2.view(-1) - value.view(-1) + 0.5
                        loss1 = (loss1 * z).mean()
                    else:
                        loss1 = loss1.mean()
                    if args.beta:
                        loss1 += args.beta * (F.softmax(y1, dim=1) * F.log_softmax(y1, dim=1)).sum(dim=1).mean()
                    if args.value_loss_min_weight == 1.0:
                        loss2 = bce_with_logits_loss(y2, t2)
                        loss3 = bce_with_logits_loss(y2, value)
                    else:
                        loss2, loss3, _ = weighted_value_losses(y2, t2, value, args.value_loss_min_weight)
                        loss2 = loss2 / value_weight_mean
                        loss3 = loss3 / value_weight_mean
                    loss = loss1 + (1 - val_lambda) * loss2 + val_lambda * loss3
                scaler.scale(loss / accum_target).backward()

                accum_loss1 += loss1.item()
                accum_loss2 += loss2.item()
                accum_loss3 += loss3.item()
                accum_loss += loss.item()

                if accum_count == accum_target:
                    if args.clip_grad_max_norm:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad_max_norm)
                    if warming_up:
                        apply_warmup_lr()
                    scaler.step(optimizer)
                    scaler.update()

                    t += 1
                    steps += 1
                    sum_loss1 += accum_loss1 / accum_count
                    sum_loss2 += accum_loss2 / accum_count
                    sum_loss3 += accum_loss3 / accum_count
                    sum_loss += accum_loss / accum_count

                    if args.use_swa and epoch >= args.swa_start_epoch and t % swa_freq_updates == 0:
                        swa_model.update_parameters(model)

                    # print train loss
                    if t % eval_interval == 0:
                        compiled_model.eval()

                        x1, x2, t1, t2, value = test_dataloader.sample()
                        with torch.no_grad():
                            y1, y2 = forward_model(x1, x2)

                            loss1 = cross_entropy_loss(y1, t1).mean()
                            loss2 = bce_with_logits_loss(y2, t2)
                            loss3 = bce_with_logits_loss(y2, value)
                            loss = loss1 + (1 - val_lambda) * loss2 + val_lambda * loss3

                            logging.info('epoch = {}, steps = {}, train loss = {:.07f}, {:.07f}, {:.07f}, {:.07f}, test loss = {:.07f}, {:.07f}, {:.07f}, {:.07f}, test accuracy = {:.07f}, {:.07f}'.format(
                                epoch, t,
                                sum_loss1 / steps, sum_loss2 / steps, sum_loss3 / steps, sum_loss / steps,
                                loss1.item(), loss2.item(), loss3.item(), loss.item(),
                                accuracy(y1, t1), binary_accuracy(y2, t2)))

                        steps_epoch += steps
                        sum_loss1_epoch += sum_loss1
                        sum_loss2_epoch += sum_loss2
                        sum_loss3_epoch += sum_loss3
                        sum_loss_epoch += sum_loss

                        steps = 0
                        sum_loss1 = 0
                        sum_loss2 = 0
                        sum_loss3 = 0
                        sum_loss = 0

                    if args.lr_scheduler and args.scheduler_step_mode == 'step' and not warming_up:
                        scheduler.step()

                    accum_count = 0

        steps_epoch += steps
        sum_loss1_epoch += sum_loss1
        sum_loss2_epoch += sum_loss2
        sum_loss3_epoch += sum_loss3
        sum_loss_epoch += sum_loss

        if args.batches_per_update > 1:
            logging.info('Updating batch normalization')
            update_batch_normalization(model)

        # print train loss and test loss for each epoch
        test_loss1, test_loss2, test_loss3, test_loss, test_accuracy1, test_accuracy2, test_entropy1, test_entropy2 = test(compiled_model)

        logging.info('epoch = {}, steps = {}, train loss avr = {:.07f}, {:.07f}, {:.07f}, {:.07f}, test loss = {:.07f}, {:.07f}, {:.07f}, {:.07f}, test accuracy = {:.07f}, {:.07f}, test entropy = {:.07f}, {:.07f}'.format(
            epoch, t,
            sum_loss1_epoch / steps_epoch, sum_loss2_epoch / steps_epoch, sum_loss3_epoch / steps_epoch, sum_loss_epoch / steps_epoch,
            test_loss1, test_loss2, test_loss3, test_loss,
            test_accuracy1, test_accuracy2,
            test_entropy1, test_entropy2))

        if args.lr_scheduler and args.scheduler_step_mode == 'epoch' and not warming_up:
            scheduler.step()

        # save checkpoint
        if args.checkpoint:
            save_checkpoint()

    # save model
    if args.model:
        use_swa_model = args.use_swa and swa_model.n_averaged.item() > 0
        if use_swa_model:
            logging.info('Updating batch normalization')
            update_batch_normalization(swa_model)

            # print test loss with swa model
            test_loss1, test_loss2, test_loss3, test_loss, test_accuracy1, test_accuracy2, test_entropy1, test_entropy2 = test(swa_model)

            logging.info('epoch = {}, steps = {}, swa test loss = {:.07f}, {:.07f}, {:.07f}, {:.07f}, swa test accuracy = {:.07f}, {:.07f}, swa test entropy = {:.07f}, {:.07f}'.format(
                epoch, t,
                test_loss1, test_loss2, test_loss3, test_loss,
                test_accuracy1, test_accuracy2,
                test_entropy1, test_entropy2))

        model_path = args.model.format(**{'epoch':epoch, 'step':t})
        logging.info('Saving the model to {}'.format(model_path))
        serializers.save_npz(model_path, swa_model.module if use_swa_model else model)

if __name__ == '__main__':
    main(*sys.argv[1:])
