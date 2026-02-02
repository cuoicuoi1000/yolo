import cv2
from ultralytics import YOLO

def read_image(file_path):
    """Reads an image from the specified file path."""
    image = cv2.imread(file_path)
    if image is None:
        raise FileNotFoundError(f"Image not found at path: {file_path}")
    return image

def convert_to_grayscale(image):
    """Converts a BGR image to grayscale."""
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return gray_image

def save_image(file_path, image):
    """Saves an image to the specified file path."""
    cv2.imwrite(file_path, image)


if __name__ == "__main__":
    input_path = "/home/dungdv/code/yolo/photos/person.png"
    output_path = "output/person_gray.jpg"

    # Read the image
    img = read_image(input_path)

    # Convert to grayscale
    gray_img = convert_to_grayscale(img)

    # Save the grayscale image
    save_image(output_path, gray_img)

    print(f"Grayscale image saved to {output_path}")

    model = YOLO("models/yolo11l.pt")

    results = model.predict(source=output_path, show=True)

    print(results[0].boxes.data)

    cv2.waitKey()
