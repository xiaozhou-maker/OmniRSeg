from pathlib import Path
import os
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def load_config(path):
    with Path(path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    data = config["data"]
    dataset = Path(os.environ.get("OMNIRSEG_DATA_ROOT", data["data_root"])).expanduser()
    if not dataset.is_absolute():
        dataset = PROJECT_ROOT / dataset
    dataset = dataset.resolve()
    data["data_root"] = str(dataset)
    for field, relative in [("refsfile", "omnirseg/refs(unc)_omni.p"),
                            ("instancesfile", "omnirseg/instances.json"),
                            ("audio_noise_manifest", "audio_noise_manifest_25pct.json")]:
        supplied = data.get(field)
        if "OMNIRSEG_DATA_ROOT" in os.environ or not supplied:
            data[field] = str(dataset/relative)
        else:
            supplied = Path(supplied).expanduser()
            data[field] = str(supplied if supplied.is_absolute() else PROJECT_ROOT/supplied)
    weights = Path(os.environ.get("OMNIRSEG_WEIGHTS_ROOT", PROJECT_ROOT/"weights")).expanduser().resolve()
    for field in ["eupe_weights", "text_model_path", "hubert_model_path"]:
        value = config["model"].get(field)
        if value:
            p = Path(value)
            if not p.is_absolute():
                p = weights / p.relative_to("weights") if p.parts[0] == "weights" else PROJECT_ROOT/p
            config["model"][field] = str(p)
    return config
