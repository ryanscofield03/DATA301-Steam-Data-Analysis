import time
import sys
import multiprocessing
import os
import urllib.request
import random

from dask import delayed

SHINGLE_SIZE = 5
HASH_FUNCTIONS = 20


@delayed
def calculate_norm(record):
    return np.linalg.norm(record)


@delayed
def calculate_dot_product(record1, record2):
    return np.dot(record1, record2)


def consine_similarities(bundle_data_bag, item_playtime_bag):
    item_playtime_data = item_playtime_bag.compute()
    item_playtime_dict = {item[0]: item[1] for item in item_playtime_data}

    connectedness_list = []
    for bundle in bundle_data_bag:
        bundle_items = bundle['items']
        bundle_total = delayed(0)
        num_pairs = delayed(0)
        for i in range(len(bundle_items)):
            for j in range(i + 1, len(bundle_items)):
                item1, item2 = bundle_items[i], bundle_items[j]
                playtime_record1 = item_playtime_dict.get(item1)
                playtime_record2 = item_playtime_dict.get(item2)

                if playtime_record1 is not None and playtime_record2 is not None:
                    norm1 = calculate_norm(playtime_record1)
                    norm2 = calculate_norm(playtime_record2)
                    dot_product = calculate_dot_product(playtime_record1, playtime_record2)

                    bundle_total += dot_product / (norm1 * norm2)
                    num_pairs += 1
        connectedness_list.append(
            delayed(lambda bundle_total, num_pairs: bundle_total / num_pairs if num_pairs != 0 else None)(bundle_total,
                                                                                                          num_pairs))

    return connectedness_list


def shingle(document):
    words = document.split(" ")
    return {tuple(words[position:position + SHINGLE_SIZE]) for position in range(len(words) - SHINGLE_SIZE + 1)}


def compute_shingles(documents_bag):
    return documents_bag.map(lambda review_item: shingle(review_item[1]))


def make_boolean_array(shingles, vocab_dict, sparse_array_length):
    boolean_array = np.zeros(sparse_array_length, dtype=bool)
    indices = [vocab_dict[current_shingle] for current_shingle in shingles]
    boolean_array[indices] = True
    return boolean_array


def compute_boolean_arrays(shingles_bag, vocab_dict, sparse_array_length):
    return shingles_bag.map(lambda shingles: make_boolean_array(shingles, vocab_dict, sparse_array_length))


def apply_min_hash(boolean_array, minhash_functions):
    signature = np.full(len(minhash_functions), np.inf)
    for sig_index, minhash_function in enumerate(minhash_functions):
        hash_indices = np.where(boolean_array)[0]
        hash_values = minhash_function[hash_indices]
        signature[sig_index] = np.min(hash_values)
    return signature


def make_vocab(shingles_bag):
    vocab = list(shingles_bag.fold(lambda x, y: x.union(y), initial=set()).compute())
    random.shuffle(vocab)
    vocab_dict = {vocab[i]: i for i in range(len(vocab))}
    return vocab, vocab_dict


def make_signatures(shingles_bag):
    vocab, vocab_dict = make_vocab(shingles_bag)
    sparse_array_length = len(vocab)

    minhash_functions = [np.random.permutation(range(1, sparse_array_length + 1)) for _ in range(HASH_FUNCTIONS)]

    boolean_arrays_bag = compute_boolean_arrays(shingles_bag, vocab_dict, sparse_array_length)
    return boolean_arrays_bag.map(lambda boolean_array: apply_min_hash(boolean_array, minhash_functions))


def jaccard_similarity(A, B):
    intersection = len(np.intersect1d(A, B))
    union = len(np.union1d(A, B))
    return intersection / union


def minhash_results(bundle_items, item_text_bag):
    item_text_bag_filtered = item_text_bag.filter(lambda record: int(record[0]) in bundle_items)
    shingles = compute_shingles(item_text_bag_filtered)
    signatures = make_signatures(shingles)
    connectedness_bag = signatures.product(signatures) \
        .filter(lambda x: x[0] is not x[1]) \
        .map(lambda pair: jaccard_similarity(pair[0], pair[1]))

    if connectedness_bag.count().compute() >= 2:
        return connectedness_bag.mean().compute()
    else:
        return None


def find_connectedness_of_bundles(bundle_data, text_data, item_playtime_bag):
    cosine_results = delayed(consine_similarities(bundle_data, item_playtime_bag))
    minhash_result = bundle_data.map(lambda bundle: minhash_results(bundle['items'], text_data))

    return (bundle_data.map(lambda bundle: bundle['bundle_name']).compute(),
            cosine_results.compute(), minhash_result.compute())


if __name__ == "__main__":
    import urllib.request
    import shutil
    import gzip
    from dask import bag as db
    import numpy as np

    LINES_OF_DATA = -1
    n_cpus = multiprocessing.cpu_count()

    if len(sys.argv) == 2:
        LINES_OF_DATA = int(sys.argv[1])

    if len(sys.argv) == 3:
        n_cpus = int(sys.argv[2])

    review_url = "https://cseweb.ucsd.edu/~wckang/steam_reviews.json.gz"
    review_filename_unzipped = "steam_reviews.json"
    review_filename = "steam_reviews.json.gz"

    bundle_url = "https://datarepo.eng.ucsd.edu/mcauley_group/data/steam/bundle_data.json.gz"
    bundle_filename_unzipped = "bundle_data.json"
    bundle_filename = "bundle_data.json.gz"

    # download files
    urllib.request.urlretrieve(review_url, review_filename)
    urllib.request.urlretrieve(bundle_url, bundle_filename)


    def unzip(source, dest):
        with gzip.open(source, 'rb') as file_in:
            with open(dest, 'wb') as file_out:
                shutil.copyfileobj(file_in, file_out)


    # unzip files
    unzip(review_filename, review_filename_unzipped)
    unzip(bundle_filename, bundle_filename_unzipped)


    def process_bundle_file(input_filename):
        bag = db.read_text(input_filename)
        return bag.map(lambda item: process_bundle(item)).filter(lambda item: item is not None)


    def process_bundle(bundle):
        bundle_dict = eval(bundle)

        items = []
        for item in bundle_dict["items"]:
            item = item["item_id"]

            # weird processing because some bundle item lists are in the form of ['1, 2, 3', '4', '5']....
            sublist = item.split(",")
            if item != "":
                if len(sublist) > 1:
                    for subitem in sublist:
                        items.append(int(subitem))
                else:
                    items.append(int(item))

        return {"bundle_name": bundle_dict["bundle_name"], "items": items}


    bundle_data = process_bundle_file(bundle_filename_unzipped)

    bundle_items = set(
        bundle_data.map(lambda record: record['items']).flatten().map(lambda id: int(id)).distinct().compute())


    def large_process_review_text(review):
        review_dict = eval(review)

        if int(review_dict['product_id']) in bundle_items:
            product_id = review_dict['product_id']
            text = review_dict['text'].replace('\n', ' ')

            return product_id, text
        else:
            return None


    def large_process_review_hours_played(review):
        review_dict = eval(review)

        if int(review_dict['product_id']) in bundle_items:
            username = review_dict['username']
            product_id = int(review_dict['product_id'])
            hours = review_dict.get('hours', 0)
            return product_id, username, hours
        else:
            return None


    def large_process_get_names(review):
        review_dict = eval(review)
        if int(review_dict['product_id']) in bundle_items:
            return review_dict['username']
        else:
            return None


    def process_data(input_filename, process_function, num_lines=-1):
        bag = db.read_text(input_filename, blocksize="100MB")
        if num_lines == -1:
            return bag.map(lambda item: process_function(item)).filter(lambda item: item is not None)
        else:
            processed_bag = bag.map(lambda item: process_function(item)).filter(lambda item: item is not None)
            return processed_bag.take(num_lines, npartitions=-1, compute=False)


    def make_vector(item_data):
        vector = np.zeros(number_of_users)
        for user in item_data[1]:
            index = user_index_map.get(user[1], -1)
            if index != -1:
                vector[index] = user[2]

        return item_data[0], vector


    item_text_bag_unformatted = process_data(review_filename_unzipped, large_process_review_text, LINES_OF_DATA)
    item_playtime_bag_unformatted = process_data(review_filename_unzipped, large_process_review_hours_played,
                                                 LINES_OF_DATA)
    users = process_data(review_filename_unzipped, large_process_get_names, LINES_OF_DATA).distinct().compute()
    user_index_map = {user: index for index, user in enumerate(users)}
    number_of_users = len(users)
    print("computed users")

    item_playtime_bag_vector_uncomputed = item_playtime_bag_unformatted.groupby(lambda x: x[0]).map(make_vector)
    item_playtime_bag_vector_computed = item_playtime_bag_vector_uncomputed.compute()
    print(f"actual amount of data left over {len(item_playtime_bag_vector_computed)}")
    item_playtime_bag = db.from_sequence(item_playtime_bag_vector_computed)
    print("computed item playtime")

    # groupby + map seems to outperform a foldby here
    item_text_bag_uncomputed = item_text_bag_unformatted.groupby(lambda x: x[0]).map(
        lambda group: (group[0], ' '.join(item[1] for item in group[1])))
    item_text_bag = db.from_sequence(item_text_bag_uncomputed.compute())
    print("computed item text")

    print("finished setup")

    del item_text_bag_unformatted
    del item_playtime_bag_unformatted
    del users
    del number_of_users
    del item_playtime_bag_vector_uncomputed
    del item_playtime_bag_vector_computed

    from dask.distributed import LocalCluster
    from dask.distributed import Client

    cluster = LocalCluster(n_workers=n_cpus, threads_per_worker=1, memory_limit="8GB")
    print(cluster)
    client = cluster.get_client()

    time_start = time.time()
    result = find_connectedness_of_bundles(bundle_data, item_text_bag, item_playtime_bag)
    print(result)

    total = 0
    count = 0
    cosine_total = 0
    cosine_count = 0
    minhash_total = 0
    minhash_count = 0
    bundle_name, cosine, minhash = result
    for i in range(len(bundle_name)):
        bundle_name, cosine, minhash = bundle_name[i], cosine[i], minhash[i]
        bundle_connectedness_average = None
        bundle_total = 0
        if cosine is not None:
            bundle_total += cosine
            cosine_total += cosine
            cosine_count += 1
        if minhash is not None:
            bundle_total += minhash
            minhash_total += minhash
            minhash_count += 1

        if cosine is not None and minhash is not None:
            bundle_connectedness_average = bundle_total / 2
            count += 1
        elif cosine is None and minhash is None:
            pass
        else:
            bundle_connectedness_average = bundle_total
            count += 1

        print(f'{bundle_name}: cosine: {cosine}, minhash: {minhash}, average: {bundle_connectedness_average}')

        count += 1
        total += bundle_connectedness_average

    if (count > 0):
        print(f'total average: {total / count}')
    if cosine_count > 0:
        print(f'cosine average: {cosine_total / cosine_count}')
    if minhash_count > 0:
        print(f'minhash average: {minhash_total / minhash_count}')

    time_end = time.time()
    print(f"elapsed time is {time_end - time_start}")

    client.shutdown()