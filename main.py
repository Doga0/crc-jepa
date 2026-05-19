import argparse
import os
import logging
import pprint
import yaml

from training import main as app_main

parser = argparse.ArgumentParser()

parser.add_argument(
    '--fname', type=str,
    help='name of config file to load',
    default='configs.yaml')

parser.add_argument(
    '--devices', type=str, nargs='+', default=['cuda:0'],
    help='which devices to use on local machine')


def process_main():
    args = parser.parse_args()

    # Set visible GPU
    os.environ['CUDA_VISIBLE_DEVICES'] = args.device.split(':')[-1]

    # Logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger()

    logger.info(f'called-params {args.fname}')

    # Load config
    with open(args.fname, 'r') as y_file:
        params = yaml.load(y_file, Loader=yaml.FullLoader)

    logger.info('loaded params...')
    pp = pprint.PrettyPrinter(indent=4)
    pp.pprint(params)

    # Run training
    app_main(args=params)


if __name__ == '__main__':
    process_main()