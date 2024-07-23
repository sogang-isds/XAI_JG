import codes

def main(args):
    type = args.type
    if args.companies:
        companies = args.companies
    else:
        companies = 'all.txt'
    
    comp = codes.DataCache.load_company_list(companies)
    if type == 'absolute' or type == 'abs':
        codes.GradioInterface(comp)
    elif type == 'relative' or type == 'rel':
        all_bm25_res_search.main(comp)
    else:
        print('Invalid type')
        return

if __name__ == '__main__':
    '''
    arguments:
        -type: type of the search (select between absolute or relative category in articles of incorporation)
    '''
    parser = argparse.ArgumentParser()
    parser.add_argument('--type', type=str, required=True, help='type of the search (select between absolute(abs) or relative(rel) category in articles of incorporation)')
    parser.add_argument('--companies', type=str, required=False, help='companies to search, put ids seperated with "," without blank spaces. default is "all"')
    args = parser.parse_args()
    main(args)
    