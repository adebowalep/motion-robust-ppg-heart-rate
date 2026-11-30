"""Command line interface: ``ppg-hr evaluate`` and ``ppg-hr estimate``."""
import argparse
import sys

from .config import HOP_SECONDS, WINDOW_SECONDS
from .evaluation import evaluate_dataset, mae_at_availability, summarise_errors
from .io import load_signals
from .pipeline import estimate_pulse_rate


def build_parser():
    """Return the argument parser."""
    parser = argparse.ArgumentParser(prog='ppg-hr', description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    evaluate = commands.add_parser('evaluate', help='score a dataset folder')
    evaluate.add_argument('--data-dir', default='data/troika')
    estimate = commands.add_parser('estimate', help='estimate one recording')
    estimate.add_argument('data_file')
    return parser


def main(argv=None):
    """Run the command line interface."""
    arguments = build_parser().parse_args(argv)
    if arguments.command == 'evaluate':
        errors, confidence, per_recording = evaluate_dataset(arguments.data_dir)
        for name, (recording_errors, _) in per_recording.items():
            print('%-10s MAE %5.2f BPM'
                  % (name, summarise_errors(recording_errors)['mae']))
        print('Pooled MAE %.2f BPM; at 90%% availability %.2f BPM'
              % (summarise_errors(errors)['mae'],
                 mae_at_availability(errors, confidence)))
    else:
        estimates, confidence = estimate_pulse_rate(
            *load_signals(arguments.data_file))
        print('window_end_s,bpm,confidence')
        for index, (bpm, score) in enumerate(zip(estimates, confidence)):
            print('%.0f,%.2f,%.4f'
                  % (WINDOW_SECONDS + index * HOP_SECONDS, bpm, score))
    return 0


if __name__ == '__main__':
    sys.exit(main())
