# Dog Breed and Bark Classification

This repository contains two related experiments: a PyTorch image classifier for dog-breed recognition and audio utilities for dog-bark classification. It also includes a Flask web interface for trying image predictions.

## Image classification demo

The Flask app accepts an image upload, preprocesses it, and returns a breed prediction from the configured PyTorch model. Model weights and training data are not included in the repository. When no trained checkpoint is available, the app may use an untrained model; predictions in that state are not meaningful.

Run the app from the repository root after installing its dependencies:

```bash
pip install -r requirements.txt
python app.py
```

Open the local address printed by Flask. Check `app.py` for the expected checkpoint path and provide a compatible trained checkpoint before relying on predictions.

## Bark audio utilities

`bark_detector/` contains an audio classification pipeline. Its data and model artifacts must be prepared separately according to the paths and formats expected by that pipeline.

## Data and model requirements

- Training datasets, processed data, and model checkpoints are not bundled.
- The image model's class-index mapping must match the order used during training.
- Download and use datasets only under their respective licenses and terms.
- Review file paths and model-loading settings in the scripts before running them; some workflows expect local artifacts.

## Notes

This repository contains experimental code rather than a packaged training pipeline. The older proposed `data/`, `src/`, and notebook layout is not present in the current repository.
