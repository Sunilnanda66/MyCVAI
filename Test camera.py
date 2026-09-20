import cv2

print("Testing camera indexes...\n")

for index in range(10):

    print(f"Testing camera {index}...")

    camera = cv2.VideoCapture(index)

    if camera.isOpened():
        print(f"  ✅ Camera {index} opened")

        ret, frame = camera.read()

        if ret:
            print(f"  ✅ Camera {index} is returning frames")
            print(f"  Resolution: {frame.shape[1]} x {frame.shape[0]}")
        else:
            print(f"  ⚠️ Camera {index} opened but returned no frame")

        camera.release()

    else:
        print(f"  ❌ Camera {index} failed")

print("\nTest complete.")