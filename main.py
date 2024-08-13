import codes
import argparse


def main(args):
    type = args.type
    output_dir = args.cache_dir if args.cache_dir else "./data_cache"

    if args.companies:
        companies = args.companies
    else:
        companies = "all.txt"

    comp = codes.DataCache.load_company_list(companies)

    if type == "absolute" or type == "abs" or type == "relative" or type == "rel":
        interface = codes.GradioInterface(output_dir, type)
        interface.create_interface(comp, type)
    else:
        print("Invalid type")
        return


if __name__ == "__main__":
    """
    arguments:
        -type: type of the search (select between absolute or relative category in articles of incorporation)
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--type",
        type=str,
        required=True,
        help="type of the search (select between absolute(abs) or relative(rel) category in articles of incorporation)",
    )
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
