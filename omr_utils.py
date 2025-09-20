import cv2
import numpy as np

# Example Answer Key
ANSWER_KEY = {0: 1, 1: 3, 2: 0, 3: 2, 4: 1}

def evaluate_sheet(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

    cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=lambda c: cv2.boundingRect(c)[1])

    results = {}
    score = 0
    q_index = 0

    for i in range(0, len(cnts), 4):
        bubble_cnts = cnts[i:i + 4]
        bubble_cnts = sorted(bubble_cnts, key=lambda c: cv2.boundingRect(c)[0])

        bubbled = None
        max_val = 0
        for j, c in enumerate(bubble_cnts):
            mask = np.zeros(thresh.shape, dtype="uint8")
            cv2.drawContours(mask, [c], -1, 255, -1)
            total = cv2.countNonZero(cv2.bitwise_and(thresh, thresh, mask=mask))
            if total > max_val:
                max_val = total
                bubbled = j

        correct = ANSWER_KEY.get(q_index, None)
        results[q_index] = {"marked": bubbled, "correct": correct}

        if bubbled == correct:
            score += 1
            cv2.drawContours(image, [bubble_cnts[correct]], -1, (0, 255, 0), 2)
        else:
            if correct is not None:
                cv2.drawContours(image, [bubble_cnts[correct]], -1, (0, 255, 0), 2)
            if bubbled is not None:
                cv2.drawContours(image, [bubble_cnts[bubbled]], -1, (0, 0, 255), 2)

        q_index += 1

    return image, results, score
