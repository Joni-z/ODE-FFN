"""Continue a stopped epoch-100 screen arm under a deviation registered in the experiment plan.

Runs the frozen launch checkout's own launcher. Only its screen check is replaced, and only for
an arm that the named plan addendum lists. Everything else (clean checkout, launch commit,
screen ledger, receipts, checkpoints, time limits, dependencies) is checked by that launcher.
"""
import argparse
import importlib.util
import re
from pathlib import Path

ADDENDUM = '## Addendum 10, 5 December: continue K1-4x and R1-4x to epoch 160 (deviation)'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkout', type=Path, required=True, help='frozen launch checkout of the study')
    parser.add_argument('--plan', type=Path, required=True, help='EXPERIMENT_PLAN.md containing the addendum')
    parser.add_argument('--study', required=True, choices=['k14x', 'lrcontrols'])
    parser.add_argument('--arm', required=True)
    parser.add_argument('--submit', action='store_true', help='submit; otherwise print the schedule')
    args = parser.parse_args()

    plan = args.plan.read_text()
    section = plan.split(ADDENDUM, 1)
    if len(section) != 2:
        raise SystemExit('The deviation is not registered in the plan')
    section = section[1].split('\n## ', 1)[0]
    if not re.search(rf'`{re.escape(args.study)}`, arm `{re.escape(args.arm)}`', section):
        raise SystemExit(f'{args.study}/{args.arm} is not named in the registered deviation')

    launcher = args.checkout.resolve() / 'scripts/submit_celeba_ablation.py'
    spec = importlib.util.spec_from_file_location('frozen_submit', launcher)
    frozen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frozen)
    if frozen.CODE != args.checkout.resolve():
        raise SystemExit('Launcher does not belong to the given checkout')
    study = frozen.STUDIES[args.study]
    if args.arm not in study.arms:
        raise SystemExit(f'{args.arm} is not an arm of {args.study}')

    original = frozen.lr_screen_decision
    def registered(fid, target):
        decision = original(fid, target)
        print(f'screen: FID {fid!r} against {target!r} is {decision!r}; continued under the registered deviation')
        return 'continue'
    frozen.lr_screen_decision = registered

    if args.submit:
        frozen.submit(study, args.arm)
    else:
        for name, dependency, arm, phase, epoch, output in frozen.schedule(study, args.arm):
            print(f'{name}  afterok={dependency or "none"}  output={output}')


if __name__ == '__main__':
    main()
