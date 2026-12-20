import kagglehub
import numpy as np
from scipy.io import loadmat


def load_subject(subject):
    path = kagglehub.dataset_download("arjungoli22/dtu-eeg", path=f"S{subject}_data_preproc.mat")
    data = loadmat(path, simplify_cells=True)["data"]
    eeg = np.stack(data["eeg"])                      # (trials, samples, channels)
    wav_a = np.stack(data["wavA"])                   # (trials, samples)
    wav_b = np.stack(data["wavB"])
    labels = np.array([e["value"] for e in data["event"]["eeg"]])
    channels = list(data["dim"]["chan"]["eeg"][0])
    return eeg, wav_a, wav_b, labels, channels, data["fsample"]["eeg"]


if __name__ == "__main__":
    eeg, wav_a, wav_b, labels, channels, fs = load_subject(1)
    print("EEG:", eeg.shape, "| fs:", fs, "Hz")
    print("Audio envelopes:", wav_a.shape, wav_b.shape)
    print("Labels:", np.unique(labels, return_counts=True))
    print("Channels:", channels[:5], "...", channels[-2:])
