"""
Training, validation and test engine: copy of MariNeXt/model_code/marinext_marida_19ch/engine.py (itself a copy of
../marinext_indices/engine.py), so SegFormer is trained, selected and tested exactly as MariNeXt. Changes in this copy:
  * the network is model.build_model(in_chans, num_classes) (HuggingFace SegFormer-B0) instead of MariNeXt;
  * _array also accepts array-like views (data.ChannelSlice: the first 11 channels of the MADOS 19-channel cache).
The recipe below (augmentation, VSCP, loss, optimiser, schedule, EMA, checkpoint selection, 8x TTA) is unchanged.

Faithful to ../marinext/train.py and ../marinext/evaluation.py:
  * random flip (one of: none, horizontal, vertical, both - code list [1, 0, -1, 2, 2]) followed, with p = 0.8,
    by a 90-degree rotation k in {0,1,2,3}; identical code path to MADOS.join_transform, applied on (C, H, W);
  * VSCP copy-paste: batch of 5 -> 2 synthetic patches appended (batch of 7);
  * weighted cross-entropy, weights 1 / ln(1.03 + class_distr), ignore_index -1;
  * Adam lr 2e-4, MultiStepLR milestones [45, 65] (x0.1), stepped once per epoch;
  * EMA of the weights (decay 0.999) updated after every optimiser step, validated every epoch;
  * logits upsampled bilinearly (align_corners False) to the patch size;
  * test: 8x TTA (rot90 k = 0..3 x {identity, horizontal flip}), arg-max per view, majority vote.
Deviations, all for reproducibility / bookkeeping only:
  * the RNG state is saved and restored around validation, so validation (which reseeds for deterministic NMF
    bases, as the original does) no longer resets the augmentation stream of the next training epoch;
  * a full resume checkpoint is written every epoch (Colab sessions can disconnect);
  * the checkpoint used for testing is the EMA model of the epoch with the best validation macro F1
    (the original repository leaves the choice of epoch to the user); the last-epoch EMA is tested as well.
"""
import os, json, time, copy, random
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from config import NUM_CLASSES, CLASS_DISTR, CLASSES, CLASS_ABBR
from metrics import confusion, metrics_from_cm, overall_row, per_class_df, table1_md, table2_md, cm_frames
import visualize as viz


# ---------------------------------------------------------------- reproducibility
def seed_all(seed):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    np.random.seed(seed); random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s); random.seed(s)


def rng_state():
    st = dict(torch=torch.get_rng_state(), numpy=np.random.get_state(), python=random.getstate())
    if torch.cuda.is_available():
        st['cuda'] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st):
    # RNG states must be CPU ByteTensors; torch.load(map_location=cuda) may have moved them.
    torch.set_rng_state(st['torch'].cpu()); np.random.set_state(st['numpy']); random.setstate(st['python'])
    if 'cuda' in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in st['cuda']])


# ---------------------------------------------------------------- data
def _array(a):
    """numpy array or array-like view -> itself; path of a .npy file -> read-only memory map."""
    return np.load(a, mmap_mode='r') if isinstance(a, (str, os.PathLike)) else a


class PatchDataset(Dataset):
    """Standardised features (N, C, H, W) and labels (N, H, W): in-memory arrays or .npy memory maps."""

    def __init__(self, feat_path, lab_path, train=False):
        self.fp, self.lp, self.train = feat_path, lab_path, train
        self.n = _array(lab_path).shape[0]
        self.X = self.Y = None

    def __len__(self):
        return self.n

    def _open(self):
        if self.X is None:
            self.X = _array(self.fp); self.Y = _array(self.lp)

    @staticmethod
    def augment(x, y):
        # identical draws and transforms as MADOS.join_transform (HWC there, CHW here)
        f = [1, 0, -1, 2, 2][np.random.randint(0, 5)]
        if f == 1:
            x, y = x[:, :, ::-1], y[:, ::-1]
        elif f == 0:
            x, y = x[:, ::-1, :], y[::-1, :]
        elif f == -1:
            x, y = x[:, ::-1, ::-1], y[::-1, ::-1]
        if np.random.random() < 0.8:
            k = np.random.randint(0, 4)
            x = np.rot90(x, k, (2, 1)); y = np.rot90(y, k, (1, 0))
        return x, y

    def __getitem__(self, i):
        self._open()
        x = np.asarray(self.X[i], np.float32); y = np.asarray(self.Y[i]).astype(np.int64)
        if self.train:
            x, y = self.augment(x, y)
        return torch.from_numpy(np.array(x, np.float32)), torch.from_numpy(np.array(y, np.int64))


def vscp(image, target):
    """Very Simple Copy-Paste (../utils/vscp.py), numpy in / numpy out."""
    n = image.shape[0] // 2
    img = image[:2 * n].copy(); tgt = target[:2 * n].copy()
    ai, at = [], []
    for i in range(n):
        m = tgt[i + n] != -1
        img[i][:, m] = img[i + n][:, m]; ai.append(img[i].copy())
        tgt[i][m] = tgt[i + n][m]; at.append(tgt[i].copy())
    return np.stack(ai), np.stack(at)


def class_weights(c=1.03):
    return 1.0 / torch.log(c + torch.tensor(CLASS_DISTR, dtype=torch.float32))


class EMA:
    """Same update as timm.utils.ModelEma (ema = d * ema + (1 - d) * model on every state-dict tensor)."""

    def __init__(self, model, decay):
        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for e, m in zip(self.ema.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(self.decay).add_(m.detach(), alpha=1 - self.decay)
            else:
                e.copy_(m)


# ---------------------------------------------------------------- validation
@torch.no_grad()
def evaluate(model, loader, criterion, device, seed):
    """Single-pass evaluation on annotated pixels (as the per-epoch validation of train.py)."""
    saved = rng_state(); seed_all(seed)
    model.eval()
    cm = torch.zeros(NUM_CLASSES * NUM_CLASSES, dtype=torch.long, device=device)
    loss_sum, n_ann = 0.0, 0
    for image, target in loader:
        image, target = image.to(device, non_blocking=True), target.to(device, non_blocking=True)
        logits = F.interpolate(model(image), size=target.shape[-2:], mode='bilinear', align_corners=False)
        m = target != -1
        k = int(m.sum())
        if k == 0:
            continue
        loss_sum += float(criterion(logits, target)) * k; n_ann += k
        pred = logits.argmax(1)
        cm += torch.bincount(target[m] * NUM_CLASSES + pred[m], minlength=NUM_CLASSES ** 2)
    set_rng_state(saved)
    cm = cm.view(NUM_CLASSES, NUM_CLASSES).cpu().numpy()
    return loss_sum / max(n_ann, 1), cm


# ---------------------------------------------------------------- training
def train_run(run_dir, feature_paths, in_chans, seed, hp, device, log, num_workers=2, amp=False):
    """Train one run. Resumable: re-calling continues from checkpoints/resume_checkpoint.pth."""
    from model import build_model, count_parameters, MODEL_NAME
    d_ck = os.path.join(run_dir, 'checkpoints'); d_tr = os.path.join(run_dir, 'training'); d_va = os.path.join(run_dir, 'validation')
    for d in (d_ck, d_tr, d_va):
        os.makedirs(d, exist_ok=True)
    resume_f = os.path.join(d_ck, 'resume_checkpoint.pth')
    done_f = os.path.join(d_tr, 'TRAINING_COMPLETE.json')
    if os.path.exists(done_f):
        log(f'training already complete ({done_f})'); return json.load(open(done_f))

    seed_all(seed)
    g = torch.Generator(); g.manual_seed(seed)
    ds_tr = PatchDataset(feature_paths['train'], feature_paths['labels_train'], train=True)
    ds_va = PatchDataset(feature_paths['val'], feature_paths['labels_val'], train=False)
    kw = dict(num_workers=num_workers, pin_memory=device.type == 'cuda', worker_init_fn=seed_worker,
              persistent_workers=False)          # workers are reseeded from the saved generator every epoch -> exact resume
    dl_tr = DataLoader(ds_tr, batch_size=hp['batch'], shuffle=True, generator=g, drop_last=True, **kw)
    dl_va = DataLoader(ds_va, batch_size=hp['batch'], shuffle=False, **kw)

    model = build_model(in_chans, NUM_CLASSES).to(device)
    ema = EMA(model, hp['ema_decay']) if hp['ema'] else None
    criterion = torch.nn.CrossEntropyLoss(ignore_index=-1, weight=class_weights(hp['weight_param']).to(device),
                                          label_smoothing=hp['label_smoothing'])
    opt = torch.optim.Adam(model.parameters(), lr=hp['lr'], weight_decay=hp['weight_decay'])
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, hp['lr_steps'], gamma=hp['lr_gamma'])
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    hist, cls_rows, best = [], [], dict(epoch=0, score=-1.0)
    start = 1
    if os.path.exists(resume_f):
        ck = torch.load(resume_f, map_location=device, weights_only=False)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); sched.load_state_dict(ck['scheduler'])
        if ema is not None:
            ema.ema.load_state_dict(ck['ema'])
        scaler.load_state_dict(ck['scaler']); g.set_state(ck['loader_generator'].cpu()); set_rng_state(ck['rng'])
        hist, cls_rows, best = ck['history'], ck['classwise_history'], ck['best']
        start = ck['epoch'] + 1
        log(f'resumed from epoch {ck["epoch"]} (best so far: epoch {best["epoch"]}, {best["score"]:.4f})')
        del ck
    else:
        rows, total = count_parameters(model)
        log(f'model: {MODEL_NAME}, {in_chans} input channels, {total:,} parameters; train {len(ds_tr)} patches '
            f'({len(dl_tr)} batches/epoch), val {len(ds_va)} patches')
        json.dump(dict(model=MODEL_NAME, seed=seed, in_chans=in_chans, n_parameters=total, hyper_parameters=hp,
                       train_patches=len(ds_tr), val_patches=len(ds_va), batches_per_epoch=len(dl_tr),
                       effective_batch_with_vscp=hp['batch'] + hp['batch'] // 2 if hp['vscp'] else hp['batch'],
                       device=str(device), gpu=torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
                       torch=torch.__version__, amp=amp, num_workers=num_workers,
                       class_weights=class_weights(hp['weight_param']).tolist()),
                  open(os.path.join(d_tr, 'run_configuration.json'), 'w', encoding='utf-8'), indent=2)

    for epoch in range(start, hp['epochs'] + 1):
        t0 = time.time(); model.train()
        lsum, nsamp, skipped = 0.0, 0, 0
        for image, target in dl_tr:
            if hp['vscp']:
                ai, at = vscp(image.numpy(), target.numpy())
                image = torch.cat([image, torch.from_numpy(ai)]); target = torch.cat([target, torch.from_numpy(at)])
            image = image.to(device, non_blocking=True); target = target.long().to(device, non_blocking=True)
            if not (target != -1).any():
                skipped += 1; continue
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                logits = F.interpolate(model(image), size=image.shape[2:], mode='bilinear', align_corners=False)
                loss = criterion(logits.float(), target)
            scaler.scale(loss).backward()
            if hp['clip_grad']:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), hp['clip_grad'])
            scaler.step(opt); scaler.update()
            if ema is not None:
                ema.update(model)
            lsum += loss.item() * target.shape[0]; nsamp += target.shape[0]
        lr = opt.param_groups[0]['lr']
        t_train = time.time() - t0

        row = dict(epoch=epoch, lr=lr, train_loss=lsum / max(nsamp, 1), skipped_batches=skipped, train_time_s=t_train)
        evals = [('', model)] + ([('_ema', ema.ema)] if ema is not None else [])
        cms = {}
        for suf, net in evals:
            vl, cm = evaluate(net, dl_va, criterion, device, seed)
            m = metrics_from_cm(cm); cms[suf] = (cm, m)
            row.update({f'val_loss{suf}': vl, f'val_oa{suf}': m['oa'], f'val_macro_f1{suf}': m['macro_f1'],
                        f'val_miou{suf}': m['miou'], f'val_macro_precision{suf}': m['macro_precision'],
                        f'val_macro_recall{suf}': m['macro_recall'], f'val_kappa{suf}': m['kappa']})
            for c in range(NUM_CLASSES):
                cls_rows.append(dict(epoch=epoch, model='ema' if suf else 'model', class_name=CLASSES[c],
                                     precision=m['per_class']['precision'][c], recall=m['per_class']['recall'][c],
                                     f1=m['per_class']['f1'][c], iou=m['per_class']['iou'][c]))
        sched.step()
        row['epoch_time_s'] = time.time() - t0
        hist.append(row)

        sel_suf = '_ema' if ema is not None else ''
        score = row[f'val_{hp["selection_metric"]}{sel_suf}']
        sel_net = ema.ema if ema is not None else model
        if score > best['score']:
            best = dict(epoch=epoch, score=float(score), metric=hp['selection_metric'] + sel_suf)
            torch.save(sel_net.state_dict(), os.path.join(d_ck, 'best_model_ema.pth' if ema is not None else 'best_model.pth'))
            cm_b, m_b = cms[sel_suf]
            np.save(os.path.join(d_va, 'best_epoch_val_confusion_matrix.npy'), cm_b)
            json.dump(dict(epoch=epoch, **{k: float(v) for k, v in overall_row(m_b).items()}),
                      open(os.path.join(d_va, 'best_epoch_val_metrics.json'), 'w', encoding='utf-8'), indent=2)
        for e in hp.get('snapshot_epochs', []):
            if epoch == e:
                torch.save(sel_net.state_dict(), os.path.join(d_ck, f'epoch_{epoch:03d}_model{sel_suf}.pth'))

        pd.DataFrame(hist).to_csv(os.path.join(d_tr, 'training_history.csv'), index=False)
        pd.DataFrame(cls_rows).to_csv(os.path.join(d_va, 'val_classwise_metrics_per_epoch.csv'), index=False)
        torch.save(dict(epoch=epoch, model=model.state_dict(), ema=ema.ema.state_dict() if ema else None,
                        optimizer=opt.state_dict(), scheduler=sched.state_dict(), scaler=scaler.state_dict(),
                        loader_generator=g.get_state(), rng=rng_state(), history=hist, classwise_history=cls_rows,
                        best=best), resume_f + '.tmp')
        os.replace(resume_f + '.tmp', resume_f)
        log(f'epoch {epoch:3d}/{hp["epochs"]}  lr {lr:.1e}  train loss {row["train_loss"]:.4f}  '
            f'val loss {row["val_loss"]:.4f}  val F1/mIoU {100 * row["val_macro_f1"]:.1f}/{100 * row["val_miou"]:.1f}'
            + (f'  EMA {100 * row["val_macro_f1_ema"]:.1f}/{100 * row["val_miou_ema"]:.1f}' if ema else '')
            + f'  ({row["epoch_time_s"]:.0f}s)')

    torch.save(model.state_dict(), os.path.join(d_ck, 'final_model.pth'))
    if ema is not None:
        torch.save(ema.ema.state_dict(), os.path.join(d_ck, 'final_model_ema.pth'))
    df = pd.DataFrame(hist)
    viz.training_curves(df, os.path.join(d_tr, 'training_curves.png'), f'{os.path.basename(run_dir)}: training and validation')
    cdf = pd.DataFrame(cls_rows)
    piv = cdf[cdf.model == ('ema' if ema else 'model')].pivot(index='epoch', columns='class_name', values='f1')[CLASSES]
    piv.to_csv(os.path.join(d_va, 'val_classwise_f1_per_epoch_ema.csv'))
    summary = dict(best_epoch=best['epoch'], best_val_score=best['score'], selection_metric=best.get('metric'),
                   epochs=hp['epochs'], total_train_time_min=float(df.epoch_time_s.sum() / 60),
                   final_val=dict({k: float(v) for k, v in df.iloc[-1].items()}),
                   best_val=dict({k: float(v) for k, v in df[df.epoch == best['epoch']].iloc[0].items()}))
    json.dump(summary, open(done_f, 'w', encoding='utf-8'), indent=2)
    log(f'training complete: best epoch {best["epoch"]} ({best.get("metric")} {100 * best["score"]:.2f}), '
        f'{summary["total_train_time_min"]:.0f} min')
    return summary


# ---------------------------------------------------------------- test
def _views(x):
    out = []
    for k in range(4):
        r = torch.rot90(x, k, dims=(-2, -1)); out += [r, torch.flip(r, dims=(-1,))]
    return torch.cat(out)


def _unview(p):
    out = []
    for k in range(4):
        out += [torch.rot90(p[2 * k], -k, dims=(-2, -1)), torch.rot90(torch.flip(p[2 * k + 1], dims=(-1,)), -k, dims=(-2, -1))]
    return torch.stack(out)


@torch.no_grad()
def predict_split(model, feat_path, lab_path, names, device, seed, log, tta=True):
    """Returns per-patch predictions (TTA vote and single pass), vote agreement, mean max-softmax and CMs."""
    X = _array(feat_path); Y = _array(lab_path)
    N = X.shape[0]; H, W = X.shape[-2:]
    P_tta = np.zeros((N, H, W), np.int8); P_single = np.zeros((N, H, W), np.int8)
    AGREE = np.zeros((N, H, W), np.uint8); CONF = np.zeros((N, H, W), np.float16)
    cm_tta = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64); cm_single = cm_tta.copy()
    rows = []
    model.eval(); t0 = time.time()
    for i in range(N):
        seed_all(seed)                                   # as evaluation.py: reseed for every patch
        x = torch.from_numpy(np.array(X[i], np.float32))[None].to(device)
        y = np.asarray(Y[i]).astype(np.int64)
        xv = _views(x) if tta else x
        logits = F.interpolate(model(xv), size=(H, W), mode='bilinear', align_corners=False)
        prob = logits.softmax(1)
        pv = prob.argmax(1)
        single = pv[0]
        if tta:
            un = _unview(pv)                                                        # (8, H, W)
            counts = F.one_hot(un, NUM_CLASSES).sum(0)                              # (H, W, K)
            vote = counts.argmax(-1)                                                # ties -> lowest class index
            agree = counts.max(-1).values
            conf = _unview(prob.max(1).values).mean(0)
        else:
            vote, agree, conf = single, torch.ones_like(single), prob.max(1).values[0]
        vote = vote.cpu().numpy(); single = single.cpu().numpy()
        P_tta[i] = vote; P_single[i] = single; AGREE[i] = agree.cpu().numpy(); CONF[i] = conf.cpu().numpy()
        m = y >= 0
        c1 = confusion(y[m], vote[m]); c2 = confusion(y[m], single[m])
        cm_tta += c1; cm_single += c2
        rows.append(dict(patch=names[i], annotated_pixels=int(m.sum()),
                         correct_tta=int(np.trace(c1)), correct_single=int(np.trace(c2)),
                         accuracy_tta=np.trace(c1) / m.sum() if m.any() else np.nan,
                         accuracy_single=np.trace(c2) / m.sum() if m.any() else np.nan,
                         classes_in_gt=' '.join(CLASS_ABBR[c] for c in np.unique(y[m])),
                         mean_tta_agreement=float(agree.float().mean()) / (8 if tta else 1),
                         mean_confidence=float(conf.mean())))
        if (i + 1) % 100 == 0:
            log(f'  predicted {i + 1}/{N} patches ({time.time() - t0:.0f}s)')
    return dict(P_tta=P_tta, P_single=P_single, AGREE=AGREE, CONF=CONF, cm_tta=cm_tta, cm_single=cm_single,
                per_patch=pd.DataFrame(rows))


def write_evaluation(out_dir, cm, label, title):
    """All metric files for one confusion matrix."""
    os.makedirs(out_dir, exist_ok=True)
    m = metrics_from_cm(cm)
    counts, rowp, colp = cm_frames(cm)
    counts.to_csv(os.path.join(out_dir, f'confusion_matrix_counts_{label}.csv'))
    rowp.to_csv(os.path.join(out_dir, f'confusion_matrix_row_percent_recall_{label}.csv'))
    colp.to_csv(os.path.join(out_dir, f'confusion_matrix_column_percent_precision_{label}.csv'))
    np.save(os.path.join(out_dir, f'confusion_matrix_counts_{label}.npy'), cm)
    pcd = per_class_df(m)
    pcd.to_csv(os.path.join(out_dir, f'classwise_metrics_{label}.csv'), index=False)
    json.dump({k: float(v) for k, v in overall_row(m).items()}, open(os.path.join(out_dir, f'overall_metrics_{label}.json'), 'w', encoding='utf-8'), indent=2)
    open(os.path.join(out_dir, f'table2_confusion_{label}.md'), 'w', encoding='utf-8').write(table2_md(cm, m))
    viz.confusion_heatmaps(cm, os.path.join(out_dir, f'confusion_matrix_counts_{label}.png'),
                           os.path.join(out_dir, f'confusion_matrix_row_percent_{label}.png'), title)
    viz.classwise_bars(pcd, os.path.join(out_dir, f'classwise_metrics_{label}.png'), f'{title}: class-wise metrics')
    return m
