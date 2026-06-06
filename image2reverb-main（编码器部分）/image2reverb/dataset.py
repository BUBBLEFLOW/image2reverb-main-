import os
import csv
from pathlib import Path

import numpy as np
import soundfile
import torch
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset

from image2reverb.mel import LogMel
from image2reverb.stft import STFT


DEFAULT_ROOM_CSV_PATH = "/home/cxw/image2IR/image2reverb-main/datasets/image2reverb/room_ids.csv"
ROOM_CSV_PATH = os.environ.get("IMAGE2REVERB_ROOM_CSV", DEFAULT_ROOM_CSV_PATH)
DEFAULT_SPEECH_SAMPLES = 131072
DEFAULT_SPEECH_MEL_SHAPE = (1, 128, 256)
ROOM_GROUP_CANDIDATES = (
    "room_group",
    "room",
    "room_idx",
    "room_index",
    "room_name",
    "scene",
    "scene_id",
    "scene_idx",
    "scene_name",
)


F_EXTENSIONS = [
    ".jpg", ".JPG", ".jpeg", ".JPEG",
    ".png", ".PNG", ".ppm", ".PPM", ".bmp", ".BMP", ".tiff",
    ".wav", ".WAV", ".aif", ".aiff", ".AIF", ".AIFF"
]


def is_image_audio_file(filename):
    return any(filename.endswith(extension) for extension in F_EXTENSIONS)


def make_dataset(dir_path, required=True):
    files = []
    if not os.path.isdir(dir_path):
        if required:
            raise AssertionError(f"{dir_path} is not a valid directory.")
        return files
    for root, _, fnames in sorted(os.walk(dir_path)):
        for fname in fnames:
            if is_image_audio_file(fname):
                files.append(os.path.join(root, fname))
    return files


def _resolve_header_key(header, *candidates):
    lookup = {name.lower(): name for name in header}
    for candidate in candidates:
        key = lookup.get(candidate.lower())
        if key is not None:
            return key
    return None


def infer_room_group(sample_id: str) -> str:
    sample_id = str(sample_id).strip()
    if not sample_id:
        return ""
    if "_" in sample_id:
        prefix = sample_id.split("_", 1)[0].strip()
        if prefix:
            return prefix
    return sample_id


def load_room_points_map(csv_path: str):
    points = {}
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")

        header = [h.strip() for h in reader.fieldnames]
        rid_key = _resolve_header_key(header, "Room_id", "room_id")
        if rid_key is None:
            raise ValueError(f"CSV must contain 'Room_id' or 'room_id', got header={header}")
        room_group_key = _resolve_header_key(header, *ROOM_GROUP_CANDIDATES)

        need = ["x1", "y1", "z1", "x2", "y2", "z2"]
        for key in need:
            if key not in header:
                raise ValueError(f"CSV missing column '{key}', got header={header}")

        for row in reader:
            room_id = str(row[rid_key]).strip()
            vals = np.array([float(row[key]) for key in need], dtype=np.float32)
            room_group = infer_room_group(room_id)
            if room_group_key is not None:
                candidate = str(row[room_group_key]).strip()
                if candidate:
                    room_group = candidate
            points[room_id] = {
                "points": vals,
                "room_group": room_group,
            }

    return points


def _path_by_stem(paths):
    return {Path(path).stem.strip(): path for path in paths}


class Image2ReverbDataset(Dataset):
    def __init__(
        self,
        dataroot,
        phase="train",
        spec="stft",
        missing_points="error",
        optional_inputs=False,
        return_availability=False,
        room_csv_path=None,
        speech_samples=None,
    ):
        """
        A and B are still required for supervised train/val/test:
          A: image condition
          B: target RIR/audio spectrogram

        C speech and room/microphone positions can be optional. When optional
        data is missing, the dataset returns zero placeholders and an
        availability dict so the model can ignore that modality.
        """
        self.root = dataroot
        self.stft = LogMel() if spec == "mel" else STFT()
        self.mel = LogMel()
        self.optional_inputs = optional_inputs
        self.return_availability = return_availability
        self.missing_points = "zero" if optional_inputs and missing_points == "error" else missing_points

        self.room_csv_path = self._resolve_room_csv_path(room_csv_path)
        if self.room_csv_path and os.path.isfile(self.room_csv_path):
            self.room_points_map = load_room_points_map(self.room_csv_path)
        elif self.missing_points == "error":
            raise FileNotFoundError(
                f"Room CSV not found: {self.room_csv_path}. "
                "Pass room_csv_path, set IMAGE2REVERB_ROOM_CSV, or use missing_points='zero'."
            )
        else:
            self.room_points_map = {}

        self.dir_A = os.path.join(self.root, phase + "_A")
        self.A_paths = sorted(make_dataset(self.dir_A, required=True))

        self.dir_B = os.path.join(self.root, phase + "_B")
        self.B_paths = sorted(make_dataset(self.dir_B, required=True))
        self.B_by_stem = _path_by_stem(self.B_paths)

        self.dir_C = os.path.join(self.root, phase + "_C")
        self.C_paths = sorted(make_dataset(self.dir_C, required=not optional_inputs))
        self.C_by_stem = _path_by_stem(self.C_paths)

        if optional_inputs:
            self._length = min(len(self.A_paths), len(self.B_paths))
        else:
            self._length = min(len(self.A_paths), len(self.B_paths), len(self.C_paths))

        self.speech_samples = speech_samples or self._infer_speech_samples()
        self.zero_speech = np.zeros((self.speech_samples,), dtype=np.float32)
        self.zero_speech_spec = torch.zeros(DEFAULT_SPEECH_MEL_SHAPE, dtype=torch.float32)

        self.img_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

    def _resolve_room_csv_path(self, room_csv_path):
        if room_csv_path:
            return room_csv_path
        dataset_csv = os.path.join(self.root, "room_ids.csv")
        if os.path.isfile(dataset_csv):
            return dataset_csv
        return ROOM_CSV_PATH

    def _infer_speech_samples(self):
        if not self.C_paths:
            return DEFAULT_SPEECH_SAMPLES
        try:
            speech, _ = soundfile.read(self.C_paths[0])
            speech = np.asarray(speech, dtype=np.float32)
            if speech.ndim > 1:
                speech = np.mean(speech, axis=-1)
            return int(speech.shape[0])
        except Exception:
            return DEFAULT_SPEECH_SAMPLES

    def _get_indexed_or_stem_path(self, paths, by_stem, room_id, index):
        path = by_stem.get(room_id)
        if path:
            return path
        if index < len(paths):
            return paths[index]
        return None

    def _load_points(self, room_id, a_path):
        entry = self.room_points_map.get(room_id, None)
        room_group = infer_room_group(room_id)
        room_available = entry is not None
        if entry is not None:
            if isinstance(entry, dict):
                pts6 = entry["points"]
                room_group = entry.get("room_group") or room_group
            else:
                pts6 = entry
            return pts6.astype(np.float32), room_available, room_group

        if self.missing_points == "error":
            raise KeyError(f"Room_id '{room_id}' not found in CSV ({self.room_csv_path}). A_path={a_path}")
        if self.missing_points == "zero":
            return np.zeros((6,), dtype=np.float32), False, room_group
        if self.missing_points == "nan":
            return np.full((6,), np.nan, dtype=np.float32), False, room_group
        raise ValueError(f"Unknown missing_points option: {self.missing_points}")

    def _load_speech(self, room_id, index):
        c_path = self._get_indexed_or_stem_path(self.C_paths, self.C_by_stem, room_id, index)
        if not c_path:
            return self.zero_speech.copy(), self.zero_speech_spec.clone(), "", False

        speech, _ = soundfile.read(c_path)
        speech = np.asarray(speech, dtype=np.float32)
        if speech.ndim > 1:
            speech = np.mean(speech, axis=-1)
        return speech, self.mel.transform(speech), c_path, True

    def __getitem__(self, index):
        if index >= len(self):
            return None

        a_path = self.A_paths[index]
        image = Image.open(a_path)
        a_tensor = self.img_transform(image.convert("RGB"))
        room_id = Path(a_path).stem.strip()

        pts6, room_available, room_group = self._load_points(room_id, a_path)

        b_path = self._get_indexed_or_stem_path(self.B_paths, self.B_by_stem, room_id, index)
        if not b_path:
            raise FileNotFoundError(f"No target audio found for image {a_path}")
        target_audio, _ = soundfile.read(b_path)
        b_spec = self.stft.transform(target_audio)

        speech, speech_spec, c_path, speech_available = self._load_speech(room_id, index)
        paths = (c_path, b_path, a_path)

        if not self.return_availability:
            return speech, speech_spec, b_spec, a_tensor, pts6, paths

        availability = {
            "image": torch.tensor(1.0, dtype=torch.float32),
            "speech": torch.tensor(1.0 if speech_available else 0.0, dtype=torch.float32),
            "room": torch.tensor(1.0 if room_available else 0.0, dtype=torch.float32),
            "sample_id": room_id,
            "rir_id": Path(b_path).stem.strip(),
            "room_group": room_group,
        }
        return speech, speech_spec, b_spec, a_tensor, pts6, paths, availability

    def __len__(self):
        return self._length

    def name(self):
        return "Image2Reverb"
