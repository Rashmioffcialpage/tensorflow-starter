import tensorflow as tf


def main():
    print(f"TensorFlow version: {tf.__version__}")
    print(f"GPU available: {bool(tf.config.list_physical_devices('GPU'))}")

    a = tf.constant([1.0, 2.0, 3.0])
    b = tf.constant([4.0, 5.0, 6.0])
    print(f"a + b = {(a + b).numpy()}")


if __name__ == "__main__":
    main()
