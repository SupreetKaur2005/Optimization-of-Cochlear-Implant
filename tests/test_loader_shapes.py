from data.npz_loader import load_one_npz

def test_load_one_npz():
    path = "PATH/TO/ONE_FILE.npz"
    mel, sentence, T = load_one_npz(path)
    assert mel.shape[1] == 80
    assert mel.shape[0] == T
    assert isinstance(sentence, str)