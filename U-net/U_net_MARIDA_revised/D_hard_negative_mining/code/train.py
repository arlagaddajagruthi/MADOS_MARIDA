# -*- coding: utf-8 -*-
'''
Author: Ioannis Kakogeorgiou
Email: gkakogeorgiou@gmail.com
Python Version: 3.7.10
Description: train.py includes the training process for the
             pixel-level semantic segmentation.

Adapted to the consolidated MARIDA classes; changes are marked with "CC:".
  * labels are 0 = ignored, 1..5 = classes; the model has 5 outputs, output channel k = class id k+1
  * loss: target-1 with ignore_index = IGNORE_ID-1 = -1, i.e. label 0 never contributes
    (PyTorch needs targets in 0..4 for 5 output channels, so label 0 cannot be passed as it is)
  * class weights from the consolidated training masks
  * best_model.pth = epoch with the best VALIDATION macro F1; the test set is not used here
  * per-epoch history, resumable state, calls removed from recent PyTorch versions replaced

EXP: Experiment D, hard-negative mining. The ONLY change against the baseline is the training loss:
    loss = baseline weighted CE + (FACTOR - 1) * sum_hard(w * CE) / sum_labelled(w)
hard = training pixels whose ORIGINAL class is Waves, Foam, Ship or Natural Organic Material and that the current
model calls Marine Debris (arg-max of the same forward pass). They count FACTOR times; FACTOR = 1 is the baseline.
The validation loss in the log stays the baseline weighted CE, so it is comparable between experiments.
Model, data, classes and metrics are imported from ../../../MARIDA/code (read only).

Architecture, optimizer, lr schedule, batch size, epochs and augmentation are the original ones.
'''

import os
import ast
import sys
import json
import random
import logging
import argparse
import time
import pandas as pd
import numpy as np
from tqdm import tqdm
from os.path import dirname as up

import torch
import torchvision.transforms as transforms
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader

sys.dont_write_bytecode = True                                       # EXP: nothing is written to the baseline folder
exp_path = up(up(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(up(up(exp_path)), 'MARIDA', 'code'))  # EXP: baseline code, read only
from unet import UNet
from dataloader import GenDEBRIS, bands_mean, bands_std, RandomRotationTransform , labels_file, class_distr, class_pixels, gen_weights
from classes import IGNORE_ID, CLASS_IDS, CLASS_NAMES, NUM_CLASSES   # CC
from metrics import Evaluation
from sklearn.metrics import precision_recall_fscore_support          # CC

root_path = os.environ.get('EXP_OUT', exp_path)                 # EXP: outputs stay in this experiment's folder
os.makedirs(os.path.join(root_path, 'logs'), exist_ok=True)

HARD_CLASSES = [12, 9, 5, 4]          # original ids: Waves, Foam, Ship, Natural Organic Material
FLAG = 8                              # added to the consolidated id of these pixels so that the flag is augmented with the mask

def experiment_loss(logits, target, flag, weight, options):
    '''target: 0 = ignored, 1..5; flag: pixel belongs to HARD_CLASSES'''
    base = torch.nn.functional.cross_entropy(logits, target-1, weight=weight, ignore_index=IGNORE_ID-1)
    hard = flag & (logits.argmax(1) == 0)                                  # channel 0 = Marine Debris
    if options['factor'] == 1 or not hard.any():
        return base, int(hard.sum())
    ce = torch.nn.functional.cross_entropy(logits, target-1, weight=weight, ignore_index=IGNORE_ID-1, reduction='none')
    norm = weight[target[target != IGNORE_ID]-1].sum()
    return base + (options['factor']-1) * ce[hard].sum() / norm, int(hard.sum())

EXPECTED_PATCHES = {'train': 694, 'val': 328, 'test': 359}    # CC: official MARIDA splits

logging.basicConfig(filename=os.path.join(root_path, 'logs','log_unet.log'), filemode='a',level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))   # CC: also on the console
logging.info('*'*10)

def seed_all(seed):
    # Pytorch Reproducibility
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
def seed_worker(worker_id):
    # DataLoader Workers Reproducibility
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

# CC: full state for an exact continuation after an interruption (weights, Adam, scheduler, RNGs)
def rng_state(g):
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None, 'loader': g.get_state()}

def set_rng_state(s, g):
    random.setstate(s['python']); np.random.set_state(s['numpy']); torch.set_rng_state(s['torch'].cpu())
    if s['cuda'] is not None: torch.cuda.set_rng_state_all([c.cpu() for c in s['cuda']])
    g.set_state(s['loader'].cpu())

def loader_options(options):
    # prefetch_factor / persistent_workers are only accepted by PyTorch when num_workers > 0
    if options['num_workers'] == 0:
        return {'num_workers': 0, 'pin_memory': options['pin_memory']}
    return {k: options[k] for k in ('num_workers', 'pin_memory', 'prefetch_factor', 'persistent_workers')}

###############################################################
# Training                                                    #
###############################################################

def main(options):
    # Reproducibility
    # Limit the number of sources of nondeterministic behavior 
    seed_all(options['seed'])
    g = torch.Generator()
    g.manual_seed(options['seed'])
    
    # Tensorboard
    writer = SummaryWriter(os.path.join(root_path, 'logs', options['tensorboard']))
    
    # Transformations
    
    transform_train = transforms.Compose([transforms.ToTensor(),
                                    RandomRotationTransform([-90, 0, 90, 180]),
                                    transforms.RandomHorizontalFlip()])
    
    transform_test = transforms.Compose([transforms.ToTensor()])
    
    standardization = transforms.Normalize(bands_mean, bands_std)
    
    # Construct Data loader
    
    if options['mode']=='train':
        
        dataset_train = GenDEBRIS('train', transform=transform_train, standardization = standardization)
        # EXP: flag the pixels of the hard original classes (training masks only)
        orig = np.load(labels_file); row = {str(n): k for k, n in enumerate(orig['names'])}; orig = orig['labels']
        for k, roi in enumerate(dataset_train.ROIs):
            dataset_train.y[k] = dataset_train.y[k] + FLAG*np.isin(orig[row[str(roi)]], HARD_CLASSES)
        del orig
        dataset_test = GenDEBRIS('val', transform=transform_test, standardization = standardization)
        
        train_loader = DataLoader(  dataset_train, 
                                    batch_size = options['batch'], 
                                    shuffle = True,
                                    **loader_options(options),
                                    worker_init_fn=seed_worker,
                                    generator=g)
        
        test_loader = DataLoader(   dataset_test, 
                                    batch_size = options['batch'], 
                                    shuffle = False,
                                    **loader_options(options),
                                    worker_init_fn=seed_worker,
                                    generator=g)
        
    elif options['mode']=='test':
        
        dataset_test = GenDEBRIS('test', transform=transform_test, standardization = standardization)
    
        test_loader = DataLoader(   dataset_test, 
                                    batch_size = options['batch'], 
                                    shuffle = False,
                                    **loader_options(options),
                                    worker_init_fn=seed_worker,
                                    generator=g)
    else:
        raise                        
    
    # CC: the complete splits must be loaded
    if options['mode']=='train':
        assert len(dataset_train) == EXPECTED_PATCHES['train'] and len(dataset_test) == EXPECTED_PATCHES['val']
        counts = np.bincount(np.concatenate([y.ravel() % FLAG for y in dataset_train.y]), minlength=NUM_CLASSES+1)[1:]
        assert (counts == class_pixels.numpy()).all(), 'class_pixels differ from the training masks'
        logging.info('train: %d patches, %d batches per epoch | val: %d patches, %d batches | image %s | class pixels %s' % (
            len(dataset_train), len(train_loader), len(dataset_test), len(test_loader), dataset_train.X[0].shape, counts.tolist()))
    else:
        assert len(dataset_test) == EXPECTED_PATCHES['test']

    # Use gpu or cpu
    
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        
    model = UNet(input_bands = options['input_channels'], 
                 output_classes = options['output_channels'], 
                 hidden_channels = options['hidden_channels'])

    model.to(device)
    logging.info('device: %s, threads: %d, torch %s, trainable parameters: %d' % (device, torch.get_num_threads(), torch.__version__, sum(p.numel() for p in model.parameters() if p.requires_grad)))

    # Load model from specific epoch to continue the training or start the evaluation
    if options['resume_from_epoch'] > 1:
        
        resume_model_dir = os.path.join(options['checkpoint_path'], str(options['resume_from_epoch']))
        model_file = os.path.join(resume_model_dir, 'model.pth')
        logging.info('Loading model files from folder: %s' % model_file)

        checkpoint = torch.load(model_file, map_location = device)
        model.load_state_dict(checkpoint)

        del checkpoint  # dereference
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Weighted Cross Entropy Loss & adam optimizer
    weight = gen_weights(class_distr, c = options['weight_param'])
    logging.info('class distribution: %s | class weights: %s' % (class_distr.tolist(), weight.tolist()))
    ce = torch.nn.CrossEntropyLoss(ignore_index=IGNORE_ID-1, reduction= 'mean', weight=weight.to(device))
    criterion = lambda logits, target: ce(logits, target-1)     # CC: ids 1..5 -> channels 0..4, id 0 -> ignored

    optimizer = torch.optim.Adam(model.parameters(), lr=options['lr'], weight_decay=options['decay'])

    # Learning Rate scheduler
    if options['reduce_lr_on_plateau']==1:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=10)
    else:
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, options['lr_steps'], gamma=0.1)

    # Start training
    start = options['resume_from_epoch'] + 1
    epochs = options['epochs']
    eval_every = options['eval_every']

    
    # Write model-graph to Tensorboard
    if options['mode']=='train':
        dataiter = iter(train_loader)
        image_temp, _ = next(dataiter)
        writer.add_graph(model, image_temp.to(device))
        del dataiter
        
        ###############################################################
        # Start Training                                              #
        ###############################################################
        history = []                                              # CC
        best = {'epoch': 0, 'macroF1': -1.0}
        state_file = os.path.join(options['checkpoint_path'], 'resume_state.pth')
        os.makedirs(options['checkpoint_path'], exist_ok=True)
        if options['resume'] and os.path.exists(state_file):
            st = torch.load(state_file, map_location=device, weights_only=False)
            model.load_state_dict(st['model']); optimizer.load_state_dict(st['optimizer']); scheduler.load_state_dict(st['scheduler'])
            set_rng_state(st['rng'], g)
            history, best, start = st['history'], st['best'], st['epoch'] + 1
            logging.info('resumed after epoch %d' % st['epoch'])

        model.train()
        
        for epoch in range(start, epochs+1):
            t0 = time.time()
            training_loss = []
            training_batches = 0
            patches_seen = 0                                      # CC
            skipped = 0
            hard_seen = 0                                         # EXP
            
            i_board = 0
            for (image, target) in tqdm(train_loader, desc="training"):
                
                image = image.to(device)
                target = target.to(device)
                patches_seen += target.shape[0]
                flag = target >= FLAG; target = target % FLAG          # EXP

                # CC: Clouds are ignored now, so a batch can be without any usable label. Its mean loss is
                # 0/0 = NaN and would destroy the weights: no update for it (as in the MariNeXt engine.py).
                if not (target != IGNORE_ID).any():
                    skipped += 1
                    i_board += 1
                    continue
    
                optimizer.zero_grad()
                
                logits = model(image)
                
                loss, n_hard = experiment_loss(logits, target, flag, weight.to(device), options)     # EXP
                hard_seen += n_hard
    
                loss.backward()
    
                training_batches += target.shape[0]
    
                training_loss.append((loss.data*target.shape[0]).tolist())
                
                optimizer.step()
                
                # Write running loss
                writer.add_scalar('training loss', loss , (epoch - 1) * len(train_loader)+i_board)
                i_board+=1
            
            assert patches_seen == len(dataset_train)             # CC: the whole training set was used
            assert np.isfinite(training_loss).all()
            lr_used = optimizer.param_groups[0]['lr']
            t_train = time.time() - t0
            logging.info("EPOCH %d/%d: %d patches in %d batches, %d without usable label, lr %g, %.0f s" % (
                epoch, epochs, patches_seen, i_board, skipped, lr_used, t_train))
            logging.info("Training loss was: " + str(sum(training_loss) / training_batches))
            
            ###############################################################
            # Start Evaluation                                            #
            ###############################################################
            
            if epoch % eval_every == 0 or epoch==1:
                model.eval()
    
                test_loss = []
                test_batches = 0
                y_true = []
                y_predicted = []
                
                with torch.no_grad():
                    for (image, target) in tqdm(test_loader, desc="testing"):
    
                        image = image.to(device)
                        target = target.to(device)
    
                        if not (target != IGNORE_ID).any(): continue      # CC: nothing to score
                        logits = model(image)
                        
                        loss = criterion(logits, target)
                                    
                        # Accuracy metrics only on annotated pixels
                        logits = torch.movedim(logits, (0,1,2,3), (0,3,1,2))
                        logits = logits.reshape((-1,options['output_channels']))
                        target = target.reshape(-1)
                        mask = target != IGNORE_ID
                        logits = logits[mask]
                        target = target[mask]
                        
                        probs = torch.nn.functional.softmax(logits, dim=1).cpu().numpy()
                        target = target.cpu().numpy()
                        
                        test_batches += target.shape[0]
                        test_loss.append((loss.data*target.shape[0]).tolist())
                        y_predicted += (probs.argmax(1) + 1).tolist()      # CC: channel k -> class id k+1
                        y_true += target.tolist()
                            
                        
                    y_predicted = np.asarray(y_predicted)
                    y_true = np.asarray(y_true)
                    
                    ####################################################################
                    # Save Scores to the .log file and visualize also with tensorboard #
                    ####################################################################
                    
                    acc = Evaluation(y_predicted, y_true)
                    logging.info("\n")
                    logging.info("Validation loss was: " + str(sum(test_loss) / test_batches) + " on %d pixels" % len(y_true))
                    logging.info("STATISTICS AFTER EPOCH " +str(epoch) + ": \n")
                    logging.info("Evaluation: " + str(acc))
    
    
                    logging.info("Saving models")
                    model_dir = os.path.join(options['checkpoint_path'], str(epoch))
                    os.makedirs(model_dir, exist_ok=True)
                    torch.save(model.state_dict(), os.path.join(model_dir, 'model.pth'))
                    
                    writer.add_scalars('Loss per epoch', {'Validation loss':sum(test_loss) / test_batches, 
                                                          'Train loss':sum(training_loss) / training_batches}, 
                                       epoch)
                    
                    writer.add_scalar('Precision/val macroPrec', acc["macroPrec"] , epoch)
                    writer.add_scalar('Precision/val microPrec', acc["microPrec"] , epoch)
                    writer.add_scalar('Precision/val weightPrec', acc["weightPrec"] , epoch)
                    
                    writer.add_scalar('Recall/val macroRec', acc["macroRec"] , epoch)
                    writer.add_scalar('Recall/val microRec', acc["microRec"] , epoch)
                    writer.add_scalar('Recall/val weightRec', acc["weightRec"] , epoch)
                    
                    writer.add_scalar('F1/val macroF1', acc["macroF1"] , epoch)
                    writer.add_scalar('F1/val microF1', acc["microF1"] , epoch)
                    writer.add_scalar('F1/val weightF1', acc["weightF1"] , epoch)
                    
                    writer.add_scalar('IoU/val MacroIoU', acc["IoU"] , epoch)
                    writer.flush()

                    # CC: history and best checkpoint (validation macro F1 only)
                    prec, rec, f1c, _ = precision_recall_fscore_support(y_true, y_predicted, labels=CLASS_IDS, zero_division=0)
                    history.append({'epoch': epoch, 'lr': lr_used, 'train_loss': sum(training_loss) / training_batches,
                                    'val_loss': sum(test_loss) / test_batches, **{'val_'+k: float(v) for k, v in acc.items()},
                                    **{'val_F1 '+n: float(v) for n, v in zip(CLASS_NAMES, f1c)},
                                    **{'val_P '+n: float(v) for n, v in zip(CLASS_NAMES, prec)}, **{'val_R '+n: float(v) for n, v in zip(CLASS_NAMES, rec)},
                                    'mined_hard_pixels': hard_seen, 'train_patches': patches_seen, 'batches': i_board, 'batches_without_label': skipped,
                                    'val_pixels': len(y_true), 'train_seconds': t_train, 'epoch_seconds': time.time() - t0})
                    pd.DataFrame(history).to_csv(os.path.join(root_path, 'logs', 'training_history.csv'), index=False)
                    if acc["macroF1"] > best['macroF1']:
                        best = {'epoch': epoch, 'macroF1': float(acc["macroF1"])}
                        torch.save(model.state_dict(), os.path.join(options['checkpoint_path'], 'best_model.pth'))
                        with open(os.path.join(options['checkpoint_path'], 'best_model.json'), 'w') as f:
                            json.dump({**best, 'selected_on': 'validation macro F1'}, f, indent=2)
                    logging.info("Best validation macro F1 so far: %.4f (epoch %d)" % (best['macroF1'], best['epoch']))
                    
    
                if options['reduce_lr_on_plateau'] == 1:
                    scheduler.step(sum(test_loss) / test_batches)
                else:
                    scheduler.step()
                    
                model.train()

            # CC: resumable state
            torch.save({'epoch': epoch, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(), 'rng': rng_state(g), 'history': history, 'best': best}, state_file + '.tmp')
            os.replace(state_file + '.tmp', state_file)

        writer.close()
        logging.info('TRAINING COMPLETE: %d epochs, best validation macro F1 %.4f at epoch %d' % (len(history), best['macroF1'], best['epoch']))
               
    # CODE ONLY FOR EVALUATION - TESTING MODE !
    elif options['mode']=='test':
        
        model.eval()

        test_loss = []
        test_batches = 0
        y_true = []
        y_predicted = []
        
        with torch.no_grad():
            for (image, target) in tqdm(test_loader, desc="testing"):

                image = image.to(device)
                target = target.to(device)

                if not (target != IGNORE_ID).any(): continue      # CC: nothing to score
                logits = model(image)
                
                loss = criterion(logits, target)

                # Accuracy metrics only on annotated pixels
                logits = torch.movedim(logits, (0,1,2,3), (0,3,1,2))
                logits = logits.reshape((-1,options['output_channels']))
                target = target.reshape(-1)
                mask = target != IGNORE_ID
                logits = logits[mask]
                target = target[mask]
                
                probs = torch.nn.functional.softmax(logits, dim=1).cpu().numpy()
                target = target.cpu().numpy()
                
                test_batches += target.shape[0]
                test_loss.append((loss.data*target.shape[0]).tolist())
                y_predicted += (probs.argmax(1) + 1).tolist()      # CC: channel k -> class id k+1
                y_true += target.tolist()
                
            y_predicted = np.asarray(y_predicted)
            y_true = np.asarray(y_true)
            
            ####################################################################
            # Save Scores to the .log file                                     #
            ####################################################################
            acc = Evaluation(y_predicted, y_true)
            logging.info("\n")
            logging.info("Test loss was: " + str(sum(test_loss) / test_batches))
            logging.info("STATISTICS: \n")
            logging.info("Evaluation: " + str(acc))


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    # Options
    parser.add_argument('--factor', default=3.0, type=float, help='loss multiplier of mined hard negatives')     # EXP
    parser.add_argument('--seed', default=0, type=int)     # EXP
    parser.add_argument('--mode', default='train', help='select between train or test ')
    parser.add_argument('--epochs', default=45, type=int, help='Number of epochs to run')
    parser.add_argument('--batch', default=5, type=int, help='Batch size')
    parser.add_argument('--resume_from_epoch', default=0, type=int, help='load model from previous epoch')
    
    parser.add_argument('--resume', default=0, type=int, help='1 = continue from checkpoints/resume_state.pth (exact continuation)')
    parser.add_argument('--input_channels', default=11, type=int, help='Number of input bands')
    parser.add_argument('--output_channels', default=NUM_CLASSES, type=int, help='Number of output classes')
    parser.add_argument('--hidden_channels', default=16, type=int, help='Number of hidden features')
    parser.add_argument('--weight_param', default=1.03, type=float, help='Weighting parameter for Loss Function')

    # Optimization
    parser.add_argument('--lr', default=2e-4, type=float, help='learning rate')
    parser.add_argument('--decay', default=0, type=float, help='learning rate decay')
    parser.add_argument('--reduce_lr_on_plateau', default=0, type=int, help='reduce learning rate when no increase (0 or 1)')
    parser.add_argument('--lr_steps', default='[40]', type=str, help='Specify the steps that the lr will be reduced')

    # Evaluation/Checkpointing
    parser.add_argument('--checkpoint_path', default=os.path.join(root_path, 'checkpoints'), help='folder to save checkpoints into (empty = this folder)')
    parser.add_argument('--eval_every', default=1, type=int, help='How frequently to run evaluation (epochs)')

    # misc
    parser.add_argument('--num_workers', default=0, type=int, help='How many cpus for loading data (0 is the main process)')
    parser.add_argument('--pin_memory', default=False, type=bool, help='Use pinned memory or not')
    parser.add_argument('--prefetch_factor', default=1, type=int, help='Number of sample loaded in advance by each worker')
    parser.add_argument('--persistent_workers', default=True, type=bool, help='This allows to maintain the workers Dataset instances alive.')
    parser.add_argument('--tensorboard', default='tsboard_segm', type=str, help='Name for tensorboard run')

    args = parser.parse_args()
    options = vars(args)  # convert to ordinary dict
    
    # lr_steps list or single float
    lr_steps = ast.literal_eval(options['lr_steps'])
    if type(lr_steps) is list:
        pass
    elif type(lr_steps) is int:
        lr_steps = [lr_steps]
    else:
        raise
        
    options['lr_steps'] = lr_steps
    
    logging.info('parsed input parameters:')
    logging.info(json.dumps(options, indent = 2))
    with open(os.path.join(root_path, 'logs', 'config_%s.json' % options['mode']), 'w') as f:   # CC
        json.dump(options, f, indent = 2)
    main(options)
