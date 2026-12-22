# Doodle Guesser

Draw something and a neural network guesses what it is, right in your browser.

**Live demo:** https://dineshwaria.github.io/doodle-guesser/

## What it can guess
cat, sun, house, tree, fish, car, apple, star, clock, umbrella

## How it works
1. A small CNN is trained in Keras on Google's [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) dataset (6,000 drawings per class).
2. The trained weights are saved to `model.json`.
3. TensorFlow.js rebuilds the model in the browser. No backend needed.
4. Your drawing is cropped, centred and resized to 28×28 before prediction.

## Tech used
HTML, CSS, JavaScript, TensorFlow.js, Python, Keras

## Run locally
Open the folder in VS Code and start `index.html` with the Live Server extension.

## Retrain
Run `train.py` in Google Colab and replace `model.json` with the downloaded file.
If you change the model layers, update them in `script.js` too.
