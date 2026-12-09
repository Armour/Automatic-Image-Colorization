#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Helper functions for read input."""

__author__ = 'Chong Guo <armourcy@email.com>'
__copyright__ = 'Copyright 2018, Chong Guo'
__license__ = 'GPL'

import os
import cv2
import numpy as np
import tensorflow as tf

from config import debug, shuffle_buffer_size, image_size, image_resize_method


def is_jpeg(file_path):
    """Return True if file_path is a regular file with a JPEG header."""
    if not os.path.isfile(file_path):
        return False
    try:
        with open(file_path, 'rb') as f:
            return f.read(3) == b'\xff\xd8\xff'
    except OSError:
        return False


def is_grayscale_image(img):
    """Return True if an OpenCV image array is single-channel or has identical RGB channels."""
    if img is None:
        return True
    if img.ndim == 2:
        return True
    if img.ndim == 3 and img.shape[2] >= 3:
        return bool(np.array_equal(img[:, :, 0], img[:, :, 1]) and np.array_equal(img[:, :, 1], img[:, :, 2]))
    return True


def init_file_path(directory):
    """
    Get the image file path array.
    :param directory: the directory that store images
    :return: an array of image file path
    """
    paths = []

    if not debug:
        print("Throwing all gray space images now... (this will take a long time if the training dataset is huge)")

    for file_name in sorted(os.listdir(directory)):
        # Skip files that are not JPEG
        file_path = os.path.join(directory, file_name)
        if not is_jpeg(file_path):
            continue
        if not debug:
            # Delete all gray space images
            img = cv2.imread(file_path, cv2.IMREAD_UNCHANGED)
            if is_grayscale_image(img):
                try:
                    os.remove(file_path)
                except OSError as e:
                    print("Error: %s - %s." % (e.filename, e.strerror))
                continue
        paths.append(file_path)

    return paths


def read_image(filename):
    """
    Read and store image with RGB color space.
    :param filename: the filename tensor for an image file
    :return: image with RGB color space normalized to [0, 1]
    """
    # Read image file
    content = tf.read_file(filename)
    # Decode the image with RGB color space
    rgb_image = tf.image.decode_jpeg(content, channels=3, name="color_image_original")
    # Resize image to the right image_size
    rgb_image = tf.image.resize_images(rgb_image, [image_size, image_size], method=image_resize_method)
    # Map all pixel element value into [0, 1]
    return tf.clip_by_value(tf.div(tf.cast(rgb_image, tf.float32), 255), 0.0, 1.0, name="color_image_in_0_1")


def _get_autotune():
    if hasattr(tf.data, 'AUTOTUNE'):
        return tf.data.AUTOTUNE
    if hasattr(tf.data, 'experimental') and hasattr(tf.data.experimental, 'AUTOTUNE'):
        return tf.data.experimental.AUTOTUNE
    return os.cpu_count() or 4


def get_dataset_iterator(filenames, batch_size, num_epochs=None, shuffle=False):
    """
    Dataset input which shuffles the input data and returns an iterator to get batches of images.
    :param filenames: filenames
    :param batch_size: batch size
    :param num_epochs: number of epochs for producing each string before generating an OutOfRange error
    :param shuffle: if true, the strings are randomly shuffled within each epoch
    :return: the batch image data iterator
    """
    autotune = _get_autotune()
    dataset = tf.data.Dataset.from_tensor_slices(filenames)
    if shuffle:
        dataset = dataset.shuffle(buffer_size=min(shuffle_buffer_size, max(len(filenames), 1)))
    dataset = dataset.repeat(count=num_epochs)
    dataset = dataset.map(read_image, num_parallel_calls=autotune)
    dataset = dataset.batch(batch_size=batch_size)
    dataset = dataset.prefetch(buffer_size=autotune)
    iterator = dataset.make_one_shot_iterator()
    return iterator
