"""Prepare a standalone copy of a public MMAC training entry point in an empty run directory."""
import argparse
import difflib
import shutil
from pathlib import Path

root = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser()
p.add_argument('task', choices=['1','2'])
p.add_argument('data', type=Path)
p.add_argument('run', type=Path)
a = p.parse_args()
src = root/'MMAC'/('MMAC_task'+a.task)
run = a.run.resolve()
shutil.copytree(src, run, ignore=shutil.ignore_patterns('__pycache__'))
(run/'data').symlink_to(a.data.resolve(), target_is_directory=True)

def edit(name, *pairs):
    file = run/name
    s = file.read_text()
    for old,new in pairs:
        if old not in s:
            raise ValueError((name,old))
        s = s.replace(old,new)
    file.write_text(s)

if a.task == '1':
    (run/'logs/challenge1').mkdir(parents=True)
    edit('functions.py', ("_, term_width = os.popen('stty size', 'r').read().split()", "term_width = 100"))
    edit('dataset.py', ('1. Classification of Myopic Maculopathy/', '1.Classification/'),
         ("'1. Images/1. Training Set/'", "'1.Images/2.Validation/' if val else '1.Images/1.Training/'"),
         ('2. Groundtruths/', '2.Groundtruths/'),
         ('        self.imgs = []', """        if val:
            e_file = e_file.replace('1. MMAC','2. MMAC').replace('_Training_', '_Validation_')
        self.imgs = []"""))
    edit('main.py', ('private_data=args.private_data, ', ''),
         ('loss.backward(retain_graph=True)', 'loss.backward()'),
         ('num_workers=8, pin_memory=True', 'num_workers=16, persistent_workers=True, pin_memory=True'),
         ('num_workers=4, pin_memory=True', 'num_workers=4, persistent_workers=True, pin_memory=True'),
         ('        #     main_single_val(net, valloader, epoch, test_log, optimizer)', '        main_single_val(net, valloader, epoch, test_log, optimizer)'),
         ('        # if (epoch+1)%val_epoch == 0:', ''),
         ("        print('val epoch:'", """        with open('validation.csv','a') as f:
            if epoch == 0:
                print('Epoch,Kappa,F1,Spe,Avg',file=f)
            print(epoch,kappa,f1,specificity,average_score,sep=',',file=f)
        print('val epoch:'"""))
    # The training score must not override the validation checkpoint.
    file = run/'main.py'
    s = file.read_text()
    i = s.index('                if average_score >= best_average_score:')
    j = s.index("            elif args.task == 'reg':",i)
    file.write_text(s[:i]+s[j:])
else:
    edit('datasets.py', ('            lesion,','            lesion,\n            validation=False,'),
         ('        self.ids = os.listdir(images_dir)',"""        if validation:
            images_dir = images_dir.replace('1. Training Set','2. Validation Set')
            masks_dir = masks_dir.replace('1. Training Set','2. Validation Set')
        self.ids = sorted(os.listdir(images_dir))"""))
    edit('train.py', ('    valid_dataset = MMACDataset(', '    valid_dataset = MMACDataset(validation=True,'),
         ('num_workers=8)', 'num_workers=4, persistent_workers=True)'),
         ('num_workers=4)', 'num_workers=2, persistent_workers=True)'),
         ('    set_seed(args.seed)', '    import cv2\n    cv2.setNumThreads(1)\n    set_seed(args.seed)'),
         ('verbose=True','verbose=False'),
         ('        valid_logs = valid_epoch.run(valid_loader)',"""        valid_logs = valid_epoch.run(valid_loader)
        with open('validation.csv','a') as f:
            if i == 0:
                print('Epoch,iou_score,dice_score',file=f)
            print(i,valid_logs['iou_score'],valid_logs['dice'],sep=',',file=f)
        print(train_logs,valid_logs)"""))
with (run/'changes.patch').open('w') as patch:
    for path in sorted(src.glob('*.py')):
        old = path.read_text().splitlines(True)
        new = (run/path.name).read_text().splitlines(True)
        patch.writelines(difflib.unified_diff(old,new,'a/'+path.name,'b/'+path.name))
