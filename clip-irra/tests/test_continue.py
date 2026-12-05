import logging
from pathlib import Path
import tempfile
import unittest

import torch
import yaml
from utils.options import get_args
from utils.resume import restore_training
from solver.build import build_optimizer, build_lr_scheduler


class ContinueTests(unittest.TestCase):
    def test_config_cli_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'configs.yaml'
            path.write_text(yaml.dump(dict(batch_size=64, lr=1e-5, num_epoch=60, dataset_name="RSTPReid",
                img_aug=True, output_dir='logs/RSTPReid/old_run', name='old',
                resume=True, resume_ckpt_file='stale.pth', distributed=True)))
            args = get_args(['--continue', '--checkpoint', 'new.pth',
                '--config_file', str(path), '--batch_size=32', '--lr', '2e-5',
                '--no-img-aug'])
            self.assertEqual(args.batch_size, 32)
            self.assertEqual(args.num_epoch, 60)
            self.assertEqual(args.lr, 2e-5)
            self.assertFalse(args.img_aug)
            self.assertEqual(args.output_dir, 'logs')
            self.assertEqual(args.name, 'old_resume')
            self.assertEqual(args.resume_ckpt_file, 'new.pth')
            self.assertNotIn('distributed', vars(args))
            self.assertFalse(get_args(['--config_file', str(path)]).resume)

    def test_restore_and_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / 'last.pth')
            old = get_args(['--num_epoch', '60'])
            model = torch.nn.Linear(2, 2)
            opt = build_optimizer(old, model)
            sched = build_lr_scheduler(old, opt)
            for _ in range(7):
                opt.zero_grad()
                model(torch.ones(1, 2)).sum().backward()
                opt.step()
                sched.step()
            torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(),
                            scheduler=sched.state_dict(), epoch=7), path)
            for extra in ([], ['--lr', '2e-5'], ['--num_epoch', '80']):
                args = get_args(['--continue', '--checkpoint', path] + extra)
                new = torch.nn.Linear(2, 2)
                new_opt = build_optimizer(args, new)
                new_sched = build_lr_scheduler(args, new_opt)
                epoch = restore_training(args, new, new_opt, new_sched,
                                         set(args._cli_overrides), logging.getLogger())
                self.assertEqual(epoch, 8)
                self.assertEqual(new_sched.last_epoch, 7)
                for p, q in zip(model.parameters(), new.parameters()):
                    torch.testing.assert_close(p, q)
                    torch.testing.assert_close(opt.state[p]['exp_avg'], new_opt.state[q]['exp_avg'])
                if '--lr' in extra:
                    self.assertAlmostEqual(new_sched.base_lrs[0], 2e-5)
                    self.assertAlmostEqual(new_opt.param_groups[0]['lr'], 2*opt.param_groups[0]['lr'])
                elif '--num_epoch' in extra:
                    self.assertEqual(new_sched.total_epochs, 80)
                else:
                    self.assertEqual(new_opt.param_groups[0]['lr'], opt.param_groups[0]['lr'])


if __name__ == '__main__':
    unittest.main()
