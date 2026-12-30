from pathlib import Path
import os
import random
import string

import numpy as np
from PIL import Image, ImageDraw, ImageFont

class BurnInAugmentation:

    ### random burn ins
    def __init__(self, font_directories=None, corner_probability=0.5):
        self.corner_probability = corner_probability
        self.font_paths = self._find_fonts(font_directories)

    def _find_fonts(self, font_directories):

        ###TODO
        if font_directories is None:
            font_directories = [
                Path(os.environ.get('WINDIR', r'C:\Windows')) / 'Fonts',
                Path.home() / '.fonts',
                Path('/usr/share/fonts/truetype'),
                Path('/usr/share/fonts/opentype'),
            ]

        font_paths = []
        for directory in font_directories:
            directory = Path(directory)
            if not directory.is_dir():
                continue
            font_paths.extend(directory.glob('*.ttf'))
            font_paths.extend(directory.glob('*.otf'))

        return sorted(set(font_paths))

    def _random_text(self, rng):

        ### random upper, lower text or numbers/special 
        alphabet =  string.ascii_uppercase + string.ascii_lowercase + string.digits + ' -_/:.,+*#()'


        ### mindestens 5 Buchstaben, insgesamt 5 bis 45 Zeichen
        text_length = rng.randint(5, 45)
        characters = [rng.choice(string.ascii_letters) for _ in range(5)]
        characters += [rng.choice(alphabet) for _ in range(text_length - 5)]
        rng.shuffle(characters)
        text = ''.join(characters)


        ### random space
        if rng.random() < 0.5:
            split_position = rng.randint(0, len(text) - 1)
            text = text[:split_position] + '\n' + text[split_position:]

        return text

    def _load_font(self, rng, font_size):

        if self.font_paths:
            font_path = rng.choice(self.font_paths)
            try:
                return ImageFont.truetype(str(font_path), size=font_size)
            except OSError:
                pass

        return ImageFont.load_default()

    def _render_text_mask(self, rng, text, font, stroke_width, angle):


        ### creates mask  
        measurement_canvas = Image.new('L', (1, 1), 0)
        measurement_draw = ImageDraw.Draw(measurement_canvas)
        spacing = rng.randint(0, 4)

        ###calculate needed space for text
        bbox = measurement_draw.multiline_textbbox(
            (0, 0),
            text,
            font=font,
            stroke_width=stroke_width,
            spacing=spacing
        )

        padding = 4 + stroke_width
        width = max(1, bbox[2] - bbox[0] + 2 * padding)
        height = max(1, bbox[3] - bbox[1] + 2 * padding)

        text_mask = Image.new('L', (width, height), 0)
        draw = ImageDraw.Draw(text_mask)

        ###creates text mask
        draw.multiline_text(
            (padding - bbox[0], padding - bbox[1]),
            text,
            fill=255,
            font=font,
            stroke_width=stroke_width,
            stroke_fill=255,
            spacing=spacing,
        )


        ### get working function for every pillow version
        resampling = getattr(Image, 'Resampling', Image).BICUBIC


        ### random rotate
        return text_mask.rotate(angle, resample=resampling, expand=True)

    def _fit_mask_to_image(self, text_mask, image_width, image_height, margin):

        ### adjust mask to image size
        available_width = max(1, image_width - 2 * margin)
        available_height = max(1, image_height - 2 * margin)
        scale = min(
            1.0,
            available_width / text_mask.width,
            available_height / text_mask.height,
        )

        if scale >= 1.0:
            return text_mask

        new_size = (
            max(1, int(round(text_mask.width * scale))),
            max(1, int(round(text_mask.height * scale))),
        )
        resampling = getattr(Image, 'Resampling', Image).BICUBIC
        return text_mask.resize(new_size, resample=resampling)

    def _choose_position(self, rng, image_width, image_height, mask_width, mask_height):

        ### random position für burn in
        max_x = max(0, image_width - mask_width)
        max_y = max(0, image_height - mask_height)

        return rng.randint(0, max_x), rng.randint(0, max_y)

    def transform(self, image, rng=None):

        if rng is None:
            rng = random

        image = np.asarray(image, dtype=np.float32)
        if image.ndim != 2:
            raise ValueError(f'Expected 2D image, got shape {image.shape}.')

        image_height, image_width = image.shape
        combined_mask = np.zeros_like(image, dtype=np.float32)


        text = self._random_text(rng)
        font_size = rng.randint(20, 34)
        stroke_width = rng.choice([ 1, 2])
        angle = rng.choice([-45, -30, -20, -10, 0, 10, 20, 30, 45])
        font = self._load_font(rng, font_size)

        text_mask = self._render_text_mask(rng, text, font, stroke_width, angle)
        text_mask = self._fit_mask_to_image(
            text_mask,
            image_width,
            image_height,
            margin=5,
        )
        x_position, y_position = self._choose_position(rng, image_width, image_height, 
                                                       text_mask.width, text_mask.height)


        ###pillow to numpy
        block_mask = np.asarray(text_mask, dtype=np.float32) / 255.0 ###normalze
        y_end = y_position + text_mask.height
        x_end = x_position + text_mask.width
        combined_mask[y_position:y_end, x_position:x_end] = np.maximum(
            combined_mask[y_position:y_end, x_position:x_end],
            block_mask,
        )


        # Full opacity in the letter interiors; retain antialiased edges.
        alpha_mask = np.clip(combined_mask, 0.0, 1.0)

        # Choose one uniform text brightness with the larger mean change
        # under the actual glyphs, weighted by their coverage (not the box).
        dark_value = rng.uniform(0.0, 0.2)
        light_value = rng.uniform(0.8, 1.0)
        dark_contrast = np.sum(alpha_mask * np.abs(image - dark_value))
        light_contrast = np.sum(alpha_mask * np.abs(image - light_value))
        if dark_contrast == light_contrast:
            text_value = rng.choice([dark_value, light_value])
        else:
            text_value = dark_value if dark_contrast > light_contrast else light_value


        ###mix text and image
        augmented_image = (image * (1.0 - alpha_mask)+ text_value * alpha_mask).astype(np.float32)

        return augmented_image, combined_mask > 0


