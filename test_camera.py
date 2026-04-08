import cv2
print("=== FULL CAMERA TEST ===")

# Try all common camera indexes
for i in range(4):
    cap = cv2.VideoCapture(i)
    print(f"Trying camera {i}:", cap.isOpened())
    
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            print(f"✅ CAMERA {i} WORKS! Size: {frame.shape}")
            cv2.imshow(f'Camera {i}', frame)
            cv2.waitKey(2000)  # Show for 2 sec
            cap.release()
            cv2.destroyAllWindows()
            WORKING_CAMERA = i
            break
        cap.release()
    else:
        cap.release()

print(f"Use camera index: {WORKING_CAMERA}")
