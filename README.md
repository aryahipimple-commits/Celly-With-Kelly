# Celly-With-Kelly
Your New Virtual Swim Coach. Anywhere. Any day. Anytime.

<img width="592" height="165" alt="Screenshot 2026-08-12 212109" src="https://github.com/user-attachments/assets/a57025cc-9c2a-41db-82a1-406f5956a581" />

## Features:
Analysis: Looks at a photo or video of a swimmer in the pool.
Joint Tracking: Uses a tool named YOLOv8 to find body joints like shoulders, elbows, hips, and knees.
Angle Calculation: Uses basic geometry to figure out body angles from the tracked joints.
Stroke Correction: Finds common errors for your chosen stroke, such as a dropped elbow, a wide kick, or low hips.
Training Report: Prints a clear report with specific drills to fix your form and increase your speed.

## Why an Online Coach?:
It is always available
It is affordable (completely free)
You get instant feedback

## Preparation:
Open your terminal and run the following command to install the required libraries:
'pip install --upgrade ultralytics opencv-python numpy yt-dlp'
    What each does:
    ultralytics: Detects the swimmer's joints.
    opencv-python: Reads the video files.numpy: Calculates body angles.
    yt-dlp: Downloads clips from YouTube.

## Prepare the Jetson Environment:
Press "Ctrl + C" multiple times to stop active background processes.
Navigate to your project directory: 'cd swim-stroke-pose.v1i.yolov83'. 
Initialize the python script by executing: 'python3 -u Final-Project.py4'.
When prompted by the terminal, provide the following information: Swim Stroke: Type in your specific swimming stroke (freestyle, breaststroke, butterfly, backstroke)
Then enter one of the following options: 
    A YouTube link
    A local video path (e.g., ./swim.mp4)
    A local image path (e.g., ./test_swim.jpg)5.
  
## Review Results:
The platform will process your file and generate two outputs
Swim Drill Report: A customized breakdown printed directly on your screen.
Visual Analysis: A newly saved file named output_analysis.mp4 or output_analysis.jpg featuring overlayed AI tracking lines. 

**DO NOT TYPE THE ' ' or " " SYMBOLS INTO THE CODE, THOSE ARE JUST FOR MARKING!!!!!**

Demo: https://drive.google.com/file/d/198BDhGoVs8IzVTVeYsoB0dVdQ9YS-HwQ/view?usp=sharing
