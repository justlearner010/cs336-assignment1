import regex as re

def train_bpe(input_path: str, vocab_size: int, special_tokens: list[str]) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    initial_dic = {x: bytes([x]) for x in range(256)}
    dic_len = 255
    for x in special_tokens:
        dic_len += 1
        initial_dic[dic_len] = x.encode('utf-8')
    with open(input_path, 'r', encoding='utf-8') as file:
        text = file.read()
    if not special_tokens:
        content = [text]
    else:
        trans = [re.escape(item) for item in special_tokens]
        separator_pattern = '|'.join(trans)
        content = re.split(separator_pattern, text)
    pattern = r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
    blur_chunk = [match.group() for con in content for match in re.finditer(pattern, con)]
    merges = []
    cnt = {}
    for chunk in blur_chunk:
        if chunk not in cnt:
            cnt[chunk] = 1
        else:
            cnt[chunk] += 1
    byte_chunks = {}
    for chunk, count in cnt.items():
        encoded = chunk.encode('utf-8')
        byte_tuple = tuple(bytes([byte]) for byte in encoded)
        byte_chunks[byte_tuple] = count
    while len(initial_dic) < vocab_size:
        pair_counts = {}
        for byte, count in byte_chunks.items():
            for i in range(len(byte) - 1):
                pair = byte[i:i+2]
                if pair not in pair_counts:
                    pair_counts[pair] = count
                else:
                    pair_counts[pair] += count
        if not pair_counts:
            break
        key = lambda pair: (pair_counts[pair], pair)
        best_pair = max(pair_counts, key=key)
        new_token = best_pair[0] + best_pair[1]
        dic_len += 1
        initial_dic[dic_len] = new_token
        merges.append(best_pair)
        updated_chunks = {}
        for chunk, count in byte_chunks.items():
            new_chunk = []
            i = 0
            while i < len(chunk):
                if i + 1 < len(chunk) and (chunk[i], chunk[i+1]) == best_pair:
                    new_chunk.append(new_token)
                    i += 2
                else:
                    new_chunk.append(chunk[i])
                    i += 1
            new_chunk = tuple(new_chunk)
            if new_chunk not in updated_chunks:
                updated_chunks[new_chunk] = count
            else:
                updated_chunks[new_chunk] += count
        byte_chunks = updated_chunks
    return initial_dic, merges
