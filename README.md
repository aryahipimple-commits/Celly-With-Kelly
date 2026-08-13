# Celly-With-Kelly: Your New Virtual Swim Coach. 
## Anywhere. Any day. Anytime.

<img width="592" height="165" alt="Screenshot 2026-08-12 212109" src="https://github.com/user-attachments/assets/a57025cc-9c2a-41db-82a1-406f5956a581" />

## Features:
Analysis: Looks at a photo or video of a swimmer in the pool.

Joint Tracking: Uses a tool named YOLOv8 to find body joints like shoulders, elbows, hips, and knees.

Angle Calculation: Uses basic geometry to figure out body angles from the tracked joints.

Stroke Correction: Finds common errors for your chosen stroke, such as a dropped elbow, a wide kick, or low hips.

Training Report: Prints a clear report with specific drills to fix your form and increase your speed.

## Why an Online Coach? How can it help the community?:
It is always available:  You don't have to show up at 5:30 AM if you hate mornings. You can just practice when the pool is open.

It is affordable (completely free): Private coaches cost a lot, but this lets regular people get awesome tips without going broke.

Saves video proof: You can record your swimming on your phone, upload it, and the coach draws on your video to show you what you're doing wrong.

Helps the school team: If your school coach is just an English teacher who volunteered, the virtual coach can give them actual workouts to use based on everyone's personal skill level.

Custom workouts: You get a specific plan for your events instead of just doing the exact same set as everyone else.

## Preparation:

Open your terminal and run the following command to install the required libraries:

    'pip install --upgrade ultralytics opencv-python numpy yt-dlp'
    
What each does:

ultralytics: Detects the swimmer's joints.
    
opencv-python: Reads the video files.numpy: Calculates body angles.
    
yt-dlp: Downloads clips from YouTube.

## Prepare the Jetson Environment:

Press "Ctrl + C" multiple times to stop active background processes.

Navigate to your project directory: 

    cd swim-stroke-pose.v1i.yolov83. 

Initialize the python script by executing: 
    
    'python3 -u Final-Project.py4'.

When prompted by the terminal, provide the following information -> Swim Stroke: Type in your specific swimming stroke (freestyle, breaststroke, butterfly, backstroke)

Then enter one of the following options: 
    
  A YouTube link
    
  A local video path (e.g., ./swim.mp4)
    
  A local image path (e.g., ./test_swim.jpg)5.
  
## Review Results:
The platform will process your file and generate two outputs

Swim Drill Report: A customized breakdown printed directly on your screen.

Visual Analysis: A newly saved file named output_analysis.mp4 or output_analysis.jpg featuring overlayed AI tracking lines. 

Demo: https://drive.google.com/file/d/198BDhGoVs8IzVTVeYsoB0dVdQ9YS-HwQ/view?usp=sharing
