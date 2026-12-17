"""Generate the printable ArUco marker and calibration chessboard into docs/."""
import cv2
import numpy as np

# ArUco marker: dictionary 4x4_50, id 0, with a white margin (detection needs it)
d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
marker = cv2.aruco.generateImageMarker(d, 0, 800)
marker = cv2.copyMakeBorder(marker, 100, 100, 100, 100, cv2.BORDER_CONSTANT, value=255)
cv2.imwrite("docs/aruco_4x4_50_id0.png", marker)

# Chessboard: 10 x 7 squares = 9 x 6 inner corners
sq = 100
board = np.zeros((7 * sq, 10 * sq), np.uint8)
for r in range(7):
    for c in range(10):
        if (r + c) % 2 == 0:
            board[r * sq:(r + 1) * sq, c * sq:(c + 1) * sq] = 255
board = cv2.copyMakeBorder(board, 50, 50, 50, 50, cv2.BORDER_CONSTANT, value=255)
cv2.imwrite("docs/chessboard_9x6.png", board)
print("Saved docs/aruco_4x4_50_id0.png and docs/chessboard_9x6.png")