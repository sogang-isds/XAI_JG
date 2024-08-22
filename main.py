import argparse

from codes.gradio_interface import GradioInterface
from codes.jb_use_files import DataLoader


def main(args):
    output_dir = args.cache_dir if args.cache_dir else "./data_cache"

    if args.companies:
        companies = args.companies
    else:
        companies = "all.txt"

    comp = DataLoader.load_company_list(companies)

    interface = GradioInterface(output_dir)
    interface.create_interface(comp)


if __name__ == "__main__":
    """
    arguments:
        -companies: Target companies articles of incorporation to review
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--companies",
        type=str,
        required=False,
        help='companies to search, put ids separated with "," without blank spaces. default is "all"',
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        required=False,
        help='directory to save cache files. default is "./data_cache"',
    )
    args = parser.parse_args()
    main(args)
