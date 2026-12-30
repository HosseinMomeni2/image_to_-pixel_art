# Pixel Art Converter

Converts images to pixel art using classical image processing

## How it works

1. Downsample the image to a target resolution
2. Map each pixel to the nearest color in a palette
3. Shows the image

## Usage
Just change the path of image in the code to your own image path and run:
```bash
python main.py
```

### Options

there are no options yet.

## Palettes

Palettes are some ndarrays which contain some colors. A color is an ndarray that contains three uint8 values which are the RGB values of the color.
Palettes can be selected with one of these methods:
1. Pre-made palettes in color_colections.py
2. Costum arrays as an attribute.
3. Atomatically K-means on the image.

Just pass an array of your own or the color_colections.py or choose the `k` for the K-means to run.

## Requirements
Described in the requirements.txt which can be installed with:
``` shell
pip install -r requirements.txt
```

## Example

## License

MIT