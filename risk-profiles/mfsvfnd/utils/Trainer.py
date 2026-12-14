import json
import os
import time

import torch
from torch import nn
from tqdm import tqdm

from utils.dataloader import SOURCE_IDS
from utils.metrics import get_confusionmatrix_fnd, metrics
from utils.tools import get_device

SOURCE_NAMES = {i: name for name, i in SOURCE_IDS.items()}


class Trainer():
    def __init__(self, model, dataloaders, lr, epochs, epoch_stop, save_dir, writer, save_threshold=0.0):
        """
        dataloaders: dict with 'train', 'val' and 'test' DataLoaders.
        epoch_stop:  stop when validation accuracy has not improved for this many epochs.
        save_dir:    where best_epoch<N>_<val acc>.pth and test_metrics.json are written.
        """
        self.model = model
        self.dataloaders = dataloaders
        self.num_epochs = epochs
        self.epoch_stop = epoch_stop
        self.save_threshold = save_threshold
        self.writer = writer
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.lr = lr
        self.criterion = nn.CrossEntropyLoss()

    def _run_phase(self, phase, epoch):
        if phase == 'train':
            self.model.train()
        else:
            self.model.eval()
        print('-' * 10)
        print(phase.upper())
        print('-' * 10)

        running_loss, n_seen = 0.0, 0
        tpred, tlabel, tsource = [], [], []

        for batch_data in tqdm(self.dataloaders[phase]):
            for k, v in batch_data.items():
                batch_data[k] = v.to(self.device)
            label = batch_data['label']
            source = batch_data.get('source')

            with torch.set_grad_enabled(phase == 'train'):
                outputs = self.model(**batch_data)
                _, preds = torch.max(outputs, 1)
                # cross_entropy on MPS crashes (SIGBUS) with some torch builds; gradients still flow through .cpu()
                loss = self.criterion(outputs.cpu(), label.cpu())
                if phase == 'train':
                    self.optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()

            tlabel.extend(label.detach().cpu().numpy().tolist())
            tpred.extend(preds.detach().cpu().numpy().tolist())
            if source is not None:
                tsource.extend(source.detach().cpu().numpy().tolist())
            running_loss += loss.item() * label.size(0)
            n_seen += label.size(0)

        epoch_loss = running_loss / n_seen
        print('Loss: {:.4f} '.format(epoch_loss))
        results = metrics(tlabel, tpred)
        print(results)
        get_confusionmatrix_fnd(tpred, tlabel)

        # per-dataset breakdown (only meaningful when more than one dataset is mixed)
        if len(set(tsource)) > 1:
            for sid, name in SOURCE_NAMES.items():
                idx = [i for i, s in enumerate(tsource) if s == sid]
                if idx:
                    try:
                        r = metrics([tlabel[i] for i in idx], [tpred[i] for i in idx])
                    except ValueError:  # one class only in this subset
                        continue
                    print('  [{}] n={} acc={:.4f} f1={:.4f}'.format(name, len(idx), r['acc'], r['f1']))
                    for k, v in r.items():
                        self.writer.add_scalar('{}/{}/{}'.format(k.capitalize() if k != 'acc' else 'Acc', phase, name), v, epoch + 1)

        self.writer.add_scalar('Loss/' + phase, epoch_loss, epoch + 1)
        self.writer.add_scalar('Acc/' + phase, results['acc'], epoch + 1)
        self.writer.add_scalar('F1/' + phase, results['f1'], epoch + 1)
        return results

    def train(self):
        since = time.time()
        self.device = get_device()
        self.model.to(self.device)
        best_acc_val = 0.0
        best_epoch_val = 0
        is_earlystop = False
        last_save_path = ''

        for epoch in range(self.num_epochs):
            if is_earlystop:
                break
            print('-' * 50)
            print('Epoch {}/{}'.format(epoch + 1, self.num_epochs))
            print('-' * 50)

            # Learning-rate decay of the original code: lr / (1 + 10 p)^0.75 with p = epoch / 100. The optimiser
            # is rebuilt every epoch, which also resets Adam's moment estimates; kept to match the released runs.
            p = float(epoch) / 100
            lr = self.lr / (1. + 10 * p) ** 0.75
            self.optimizer = torch.optim.Adam(params=self.model.parameters(), lr=lr)

            for phase in ['train', 'val']:
                results = self._run_phase(phase, epoch)
                if phase == 'val':
                    if results['acc'] > best_acc_val:
                        best_acc_val = results['acc']
                        best_epoch_val = epoch + 1
                        if best_acc_val > self.save_threshold:
                            save_path = os.path.join(self.save_dir, "best_epoch{}_{:.4f}.pth".format(best_epoch_val, best_acc_val))
                            torch.save(self.model.state_dict(), save_path)
                            if last_save_path and last_save_path != save_path and os.path.exists(last_save_path):
                                print('delete the previous checkpoint...')
                                os.remove(last_save_path)
                            last_save_path = save_path
                            print("saved " + save_path)
                    elif epoch + 1 - best_epoch_val >= self.epoch_stop:
                        is_earlystop = True
                        print("early stopping...")

        # test once at the end, using the best checkpoint on val (if one was saved)
        if last_save_path and os.path.exists(last_save_path):
            self.model.load_state_dict(torch.load(last_save_path, map_location=self.device))
        print('=' * 50)
        print('Final test with best val model')
        test_results = self._run_phase('test', self.num_epochs - 1)
        with open(os.path.join(self.save_dir, 'test_metrics.json'), 'w') as f:
            json.dump(test_results, f, indent=2)

        time_elapsed = time.time() - since
        print('Training complete in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))
        print("Best model on val: epoch" + str(best_epoch_val) + "_" + str(best_acc_val))
        return test_results
