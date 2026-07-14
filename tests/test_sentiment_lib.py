from sentiment_lib import START, UNK, encode


def test_encode_starts_with_start_token():
    word_index = {"good": 10}
    assert encode("good", word_index)[0] == START


def test_encode_maps_known_and_unknown_words():
    word_index = {"good": 10, "movie": 20}
    ids = encode("good movie xyzunknown", word_index)
    assert ids == [START, 10, 20, UNK]


def test_encode_lowercases_input():
    word_index = {"good": 10}
    assert encode("GOOD", word_index) == [START, 10]
