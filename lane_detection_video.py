import cv2
import numpy as np
import argparse
import math


class LaneDetector:
    """
    Lane detector based on classical computer vision techniques.

    Pipeline:
    1. Filter white and yellow lane markings in HSV color space.
    2. Detect edges using Gaussian blur and Canny edge detection.
    3. Restrict detection to a trapezoidal region of interest (ROI).
    4. Detect line segments using the Probabilistic Hough Transform.
    5. Separate detected segments into left and right lane candidates.
    6. Fit and average lane-line parameters.
    7. Apply temporal smoothing between video frames.
    8. Visualize lane boundaries, lane area, and driving direction.
    """

    def __init__(self, smooth_factor=0.75, debug=True):
        # Lane lines detected in the previous frame.
        # They are used for temporal smoothing and for handling
        # frames where a lane line is temporarily missing.
        self.prev_left_line = None
        self.prev_right_line = None

        # Weight assigned to the previous frame during smoothing.
        # A larger value produces more stable but less responsive lines.
        self.smooth_factor = smooth_factor

        # When enabled, raw Hough line segments are also displayed.
        self.debug = debug

    def color_filter(self, frame):
        """
        Extract likely lane markings using HSV color thresholds.

        White lane markings generally have high brightness and
        relatively low saturation, while yellow lane markings occupy
        a more distinctive hue range.
        """

        # Convert the input frame from BGR to HSV.
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # HSV range for white lane markings.
        lower_white = np.array([0, 0, 160])
        upper_white = np.array([180, 90, 255])

        # create a binray mask ( to focus on the topic we want)
        white_mask = cv2.inRange(hsv, lower_white, upper_white)

        # HSV range for yellow lane markings.
        lower_yellow = np.array([12, 60, 80])
        upper_yellow = np.array([40, 255, 255])
        yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)

        # Combine white and yellow masks.
        mask = cv2.bitwise_or(white_mask, yellow_mask)

        # Morphological closing reconnects small gaps in lane markings (closing operation).
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # Slight dilation makes lane structures more continuous
        # and easier to detect in the following edge-detection stage.
        mask = cv2.dilate(mask, kernel, iterations=1)

        return mask

    def region_of_interest(self, image):
        """
        Keep only the road area where lane markings are expected.

        A trapezoidal ROI removes many irrelevant edges from buildings,
        vehicles, sky, and other parts of the scene.
        """

        height, width = image.shape[:2]

        # Trapezoidal region covering the road ahead.
        # Coordinates are defined as fractions of image size so that
        # the ROI scales automatically with different resolutions.
        polygon = np.array([[
            (int(width * 0.03), height),
            (int(width * 0.38), int(height * 0.55)),
            (int(width * 0.62), int(height * 0.55)),
            (int(width * 0.97), height)
        ]], dtype=np.int32)

        # Create a black mask with the same dimensions as the input.
        mask = np.zeros_like(image)

        # Fill the ROI with white.
        cv2.fillPoly(mask, polygon, 255)

        # Preserve only pixels inside the ROI.
        roi = cv2.bitwise_and(image, mask)

        return roi

    def detect_edges(self, frame):
        """
        Detect lane-related edges using color filtering and Canny.
        """

        # First isolate likely white and yellow lane markings.
        color_mask = self.color_filter(frame)

        # Gaussian blur suppresses small high-frequency noise.
        blur = cv2.GaussianBlur(color_mask, (5, 5), 0)

        # Detect strong boundaries in the color mask.
        edges = cv2.Canny(blur, 30, 100)

        # Restrict edge detection to the road region.
        roi_edges = self.region_of_interest(edges)

        return roi_edges

    def weighted_average(self, lines):
        """
        Compute a length-weighted average of line parameters.

        Longer detected segments are generally more reliable than
        very short segments, so they receive larger weights.
        """

        if len(lines) == 0:
            return None

        slopes = []
        intercepts = []
        weights = []

        for slope, intercept, length in lines:
            slopes.append(slope)
            intercepts.append(intercept)

            # Limit the contribution of extremely long segments so that
            # a single segment does not dominate the final estimate.
            weight = min(length, 120)
            weights.append(weight)

        slope_avg = np.average(slopes, weights=weights)
        intercept_avg = np.average(intercepts, weights=weights)

        return slope_avg, intercept_avg

    def average_lane_lines(self, frame, lines):
        """
        Convert Hough line segments into one left and one right lane line.

        Detected segments are filtered by slope and geometric position,
        then represented using the line equation:

            y = slope * x + intercept

        Valid segments are separated into left and right lane candidates
        before a weighted average is calculated.
        """

        height, width = frame.shape[:2]

        left_fits = []
        right_fits = []

        # Store original Hough segments for optional debug visualization.
        raw_segments = []

        if lines is None:
            return None, None, raw_segments

        for line in lines:
            x1, y1, x2, y2 = line.reshape(4)

            # Ignore perfectly vertical segments because slope fitting
            # using y = mx + b would become numerically unstable.
            if x2 == x1:
                continue

            # Fit the segment to y = mx + b.
            slope, intercept = np.polyfit((x1, x2), (y1, y2), 1)

            # Reject nearly horizontal structures such as shadows,
            # road textures, or vehicle edges.
            if abs(slope) < 0.25:
                continue

            # Reject extremely steep structures that are unlikely
            # to represent normal lane boundaries.
            if abs(slope) > 4.0:
                continue

            # Segment length is later used as a reliability weight.
            length = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

            # Estimate where this line would intersect the bottom
            # of the image.
            x_bottom = (height - intercept) / slope

            # Save the original valid Hough segment for visualization.
            raw_segments.append((x1, y1, x2, y2))

            # Left lane candidates usually have a negative slope
            # and intersect the lower-left portion of the image.
            if slope < 0 and x_bottom < width * 0.70:
                left_fits.append((slope, intercept, length))

            # Right lane candidates usually have a positive slope
            # and intersect the lower-right portion of the image.
            elif slope > 0 and x_bottom > width * 0.30:
                right_fits.append((slope, intercept, length))

        left_line = None
        right_line = None

        # Compute a weighted average for each side.
        left_avg = self.weighted_average(left_fits)
        right_avg = self.weighted_average(right_fits)

        if left_avg is not None:
            left_line = self.make_line_points(frame, left_avg)

        if right_avg is not None:
            right_line = self.make_line_points(frame, right_avg)

        return left_line, right_line, raw_segments

    def make_line_points(self, frame, line_params):
        """
        Convert the fitted line equation y = mx + b into image endpoints.
        """

        height, width = frame.shape[:2]

        slope, intercept = line_params

        # Draw the fitted lane line from the bottom of the frame
        # to approximately the upper boundary of the ROI.
        y1 = height
        y2 = int(height * 0.55)

        # Prevent division by a slope that is effectively zero.
        if abs(slope) < 1e-6:
            return None

        x1 = int((y1 - intercept) / slope)
        x2 = int((y2 - intercept) / slope)

        # Reject clearly unrealistic extrapolated coordinates.
        if x1 < -width or x1 > 2 * width:
            return None

        if x2 < -width or x2 > 2 * width:
            return None

        return np.array([x1, y1, x2, y2], dtype=np.int32)

    def smooth_line(self, current_line, previous_line):
        """
        Apply temporal smoothing between consecutive video frames.

        The previous line receives a larger weight, reducing frame-to-frame
        jitter caused by noisy Hough detections.
        """

        # If the current frame fails to detect the lane,
        # temporarily reuse the previous estimate.
        if current_line is None:
            return previous_line

        # No smoothing is possible for the first valid frame.
        if previous_line is None:
            return current_line

        smoothed = (
            self.smooth_factor * previous_line
            + (1 - self.smooth_factor) * current_line
        )

        return smoothed.astype(np.int32)

    def draw_raw_segments(self, frame, raw_segments):
        """
        Draw the original Hough line segments for debugging.

        Blue segments indicate candidate lines detected before
        left/right lane fitting and temporal smoothing.
        """

        if not self.debug:
            return frame

        for x1, y1, x2, y2 in raw_segments:
            cv2.line(
                frame,
                (x1, y1),
                (x2, y2),
                (255, 0, 0),
                2
            )

        return frame

    def draw_lane_area(self, frame, left_line, right_line):
        """
        Draw fitted lane boundaries and shade the detected lane area.
        """

        line_image = np.zeros_like(frame)

        # Draw the fitted left lane boundary.
        if left_line is not None:
            x1, y1, x2, y2 = left_line
            cv2.line(
                line_image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                10
            )

        # Draw the fitted right lane boundary.
        if right_line is not None:
            x1, y1, x2, y2 = right_line
            cv2.line(
                line_image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                10
            )

        # Shade the road region between the two detected lane lines.
        if left_line is not None and right_line is not None:
            lx1, ly1, lx2, ly2 = left_line
            rx1, ry1, rx2, ry2 = right_line

            polygon = np.array([[
                (lx1, ly1),
                (lx2, ly2),
                (rx2, ry2),
                (rx1, ry1)
            ]], dtype=np.int32)

            cv2.fillPoly(line_image, polygon, (0, 80, 0))

        # Blend lane visualization with the original frame.
        result = cv2.addWeighted(
            frame,
            0.85,
            line_image,
            0.6,
            0
        )

        return result

    def draw_lane_direction(self, frame, left_line, right_line):
        """
        Estimate and visualize the lane direction.

        The midpoint between the two lane boundaries is calculated at
        both the bottom and upper parts of the image. The vector connecting
        these points provides an approximate road/lane direction.
        """

        # Direction estimation requires both lane boundaries.
        if left_line is None or right_line is None:
            cv2.putText(
                frame,
                "Only one lane line detected",
                (40, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2
            )

            return frame

        # Bottom and upper endpoints of the left lane.
        lx1, ly1, lx2, ly2 = left_line

        # Bottom and upper endpoints of the right lane.
        rx1, ry1, rx2, ry2 = right_line

        # Midpoint of the lane near the bottom of the image.
        bottom_center_x = int((lx1 + rx1) / 2)
        bottom_center_y = int((ly1 + ry1) / 2)

        # Midpoint of the lane near the upper part of the ROI.
        top_center_x = int((lx2 + rx2) / 2)
        top_center_y = int((ly2 + ry2) / 2)

        # Draw an arrow representing the estimated lane direction.
        cv2.arrowedLine(
            frame,
            (bottom_center_x, bottom_center_y),
            (top_center_x, top_center_y),
            (0, 0, 255),
            5,
            tipLength=0.3
        )

        dx = top_center_x - bottom_center_x

        # Image coordinates increase downward along the y-axis,
        # so the sign is reversed to define the forward direction.
        dy = bottom_center_y - top_center_y

        # Compute the lane angle relative to the forward image direction.
        angle_rad = math.atan2(dx, dy)
        angle_deg = math.degrees(angle_rad)

        cv2.putText(
            frame,
            f"Lane direction: {angle_deg:.1f} deg",
            (40, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            2
        )

        return frame

    def process_frame(self, frame):
        """
        Run the complete lane-detection pipeline on one video frame.
        """

        # Detect lane-related edges inside the road ROI.
        edges = self.detect_edges(frame)

        # Detect line segments using the Probabilistic Hough Transform.
        lines = cv2.HoughLinesP(
            edges,
            rho=1,                  # Distance resolution in pixels.
            theta=np.pi / 180,      # Angular resolution in radians.
            threshold=25,           # Minimum votes required for a line.
            minLineLength=20,       # Minimum accepted segment length.
            maxLineGap=160          # Maximum gap for merging segments.
        )

        # Convert raw Hough segments into left and right lane estimates.
        left_line, right_line, raw_segments = self.average_lane_lines(
            frame,
            lines
        )

        # Smooth detections using information from the previous frame.
        left_line = self.smooth_line(
            left_line,
            self.prev_left_line
        )

        right_line = self.smooth_line(
            right_line,
            self.prev_right_line
        )

        # Save current estimates for the next frame.
        self.prev_left_line = left_line
        self.prev_right_line = right_line

        output = frame.copy()

        # Blue: original valid Hough line segments.
        output = self.draw_raw_segments(
            output,
            raw_segments
        )

        # Green: fitted lane boundaries and detected lane area.
        output = self.draw_lane_area(
            output,
            left_line,
            right_line
        )

        # Red: estimated lane direction.
        output = self.draw_lane_direction(
            output,
            left_line,
            right_line
        )

        return output


def process_video(input_path, output_path):
    """
    Process an entire video frame by frame and save the result.
    """

    detector = LaneDetector(
        smooth_factor=0.75,
        debug=True
    )

    cap = cv2.VideoCapture(input_path)

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open video: {input_path}"
        )

    # Read video properties.
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    # Use a fallback frame rate when FPS metadata is unavailable.
    if fps <= 0:
        fps = 25

    # Configure MP4 output.
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        output_path,
        fourcc,
        fps,
        (width, height)
    )

    frame_count = 0

    while True:
        ret, frame = cap.read()

        # Stop when no more frames are available.
        if not ret:
            break

        # Process the current frame.
        output_frame = detector.process_frame(frame)

        # Save the processed frame.
        writer.write(output_frame)

        frame_count += 1

        # Print progress every 50 frames.
        if frame_count % 50 == 0:
            print(
                f"Processed {frame_count} frames..."
            )

    cap.release()
    writer.release()

    print(
        f"Done. Output saved to: {output_path}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Classical computer-vision lane detection for road videos."
    )

    parser.add_argument(
        "--input",
        default="lane_detection_demo.mp4",
        help="Input video path"
    )

    parser.add_argument(
        "--output",
        default="lane_output_improved.mp4",
        help="Output video path"
    )

    args = parser.parse_args()

    process_video(
        args.input,
        args.output
    )