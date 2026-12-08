"""Original teaching examples and paraphrases used only during supervised training."""
import random

# Each lesson has several ways to ask and several independently phrased answers.
LESSONS = {
 "yaw": ("yaw|heading|a yaw rotation|the yaw axis",
         ["Yaw is rotation about the vertical axis. A left or right turn changes heading.",
          "A change in yaw turns the body left or right around its up axis.",
          "Yaw tells us how far the robot has turned about the vertical axis."]),
 "pitch": ("pitch|the pitch axis|a pitch rotation",
           ["Pitch is forward or backward rotation about a side-to-side axis. Think of nodding.",
            "Pitch describes tipping forward or backward, as when you nod your head."]),
 "roll": ("roll|the roll axis|a roll rotation",
          ["Roll is rotation about the forward axis. It tilts one side up and the other down.",
           "Roll describes side-to-side tilt around the robot's forward axis."]),
 "gyro": ("a gyroscope|the gyro|angular rate sensing|a gyro sensor|gyroscope measurements",
          ["A gyroscope measures angular velocity. Integrating that rate estimates a change in orientation, and bias can accumulate as drift.",
           "The gyro measures how fast the robot rotates. A small bias can grow into a heading error when you integrate the readings."]),
 "accel": ("an accelerometer|specific force|acceleration sensing",
           ["An accelerometer measures specific force. At rest its reading helps estimate the direction of gravity.",
            "An accelerometer senses specific force along its axes. Motion makes a gravity-based tilt estimate less reliable."]),
 "imu": ("an IMU|the inertial measurement unit|inertial sensing|an inertial sensor",
         ["An IMU combines accelerometers and gyroscopes to measure specific force and angular velocity.",
          "An inertial measurement unit senses acceleration and rotation. Its readings help estimate orientation."]),
 "camera": ("a camera|image sensing|camera measurements|a robot camera",
            ["A camera projects light from a three-dimensional scene onto a two-dimensional image sensor.",
             "A camera measures image brightness and color. Its calibration relates image pixels to viewing directions."]),
 "calibration": ("sensor calibration|calibration|calibrating a sensor",
                 ["Calibration compares a sensor with a known reference to estimate its offset and scale.",
                  "Calibrating a sensor means measuring known inputs and correcting repeatable errors."]),
 "feedback": ("feedback control|a feedback loop|closed-loop control",
              ["A feedback controller compares a measurement with a target and adjusts its output to reduce the error.",
               "A closed loop uses the measured state to correct the next command."]),
 "motor": ("an electric motor|motor torque|a motor|electric motors",
           ["An electric motor converts electrical energy into mechanical torque. Torque can accelerate a joint.",
            "A motor produces torque through electromagnetic forces. The resulting motion depends on the load."]),
 "encoder": ("a joint encoder|motor encoders|an encoder|joint position sensing",
             ["A joint encoder measures angular position. Changes in position over time can estimate joint speed.",
              "An encoder reports the joint angle, which a controller can compare with a target."]),
 "pid": ("PID control|a PID controller|proportional integral derivative control",
         ["PID control combines the current error, accumulated error and error rate to calculate a corrective command.",
          "A PID controller uses proportional, integral and derivative terms to reduce tracking error."]),
 "attention": ("self-attention|attention in a transformer|how attention works",
               ["Self-attention forms weights from queries and keys, then uses those weights to combine value vectors.",
                "Attention lets each token use information from other relevant tokens in its context."]),
 "transformer": ("a transformer|a language model|a causal transformer|next-token prediction",
                 ["A causal transformer uses earlier tokens to predict the next token. Repeating that step generates a reply.",
                  "A language model assigns probabilities to possible next tokens based on the text so far."]),
 "diffusion": ("action diffusion|a diffusion policy|how diffusion works|motion diffusion",
               ["A diffusion policy learns to remove noise from action sequences while conditioning on an instruction.",
                "Motion diffusion starts from noise and repeatedly refines it into a sequence of movement commands."]),
 "sonic": ("SONIC|the humanoid controller|SONIC motion tokens|whole-body control",
           ["SONIC combines a motion token with the robot's recent state to produce joint targets.",
            "The SONIC controller reads a learned motion representation and feedback from the humanoid to coordinate its joints."]),
 "mqtt": ("MQTT|publish and subscribe|an MQTT topic",
          ["MQTT sends messages through a broker. Publishers write to topics and subscribers receive the messages.",
           "An MQTT broker routes messages to clients subscribed to the matching topic."]),
 "balance": ("balance|humanoid balance|why balance matters",
             ["A standing humanoid regulates its center of mass and foot contacts to stay upright.",
              "Balance depends on gravity, contact forces and how the robot moves its body."]),
 "neural": ("a neural network|neural nets|training a network",
            ["A neural network learns weights from examples by reducing a loss with gradient-based updates.",
             "Training changes the network's weights so its predictions better match the examples."]),
 "imu_drift": ("gyroscope drift|IMU drift|heading drift",
               ["A persistent gyro bias accumulates when angular velocity is integrated. An external reference can correct heading drift.",
                "Small rate errors accumulate into an orientation error over time. Calibration can reduce the bias."]),
 "depth": ("stereo depth|stereo vision|camera disparity",
           ["Stereo vision estimates depth from matching points in two calibrated views. Closer points generally have larger disparity.",
            "Two calibrated cameras see the same point at different pixel positions. That disparity helps estimate its depth."]),
}
# Captions are language supervision. Runtime movement is generated by a denoising network.
MOTIONS = {
 "wave_right": ("wave with your right hand|wave your right hand|give a right-handed wave|give me a wave with your right hand|greet us using your right arm|wave hello with your right hand|say hello with a wave|wave hello|wave to the class",
                "wave the right hand", "I will wave hello with my right hand."),
 "wave_left": ("wave with your left hand|wave your left hand|give a left-handed wave|give me a wave with your left hand|greet us using your left arm|wave hello with your left hand|lift your left hand and wave",
               "wave the left hand", "I will wave with my left hand."),
 "arms_up": ("raise both arms overhead|lift both hands up|put both arms in the air|reach up with both arms|raise your arms above your head|hands up",
             "raise both arms overhead", "I will raise both arms above my head."),
 "bow": ("bow forward|give a bow|bow|take a bow|bow to the class|bend at the waist|make a polite bow",
         "bow forward", "I will bend forward in a bow."),
 "squat": ("do a squat|squat down|bend both knees|crouch down|lower yourself into a squat|show me a squat",
           "bend the knees into a squat", "I will bend my knees and lower my body."),
 "spread": ("make a T-pose|spread your arms|extend both arms sideways|hold your arms out to the sides|form a T with your arms",
            "extend both arms out to the sides", "I will stretch my arms out to the sides."),
 "turn_left": ("turn left|rotate left|turn to your left|pivot to the left|pivot left|rotate counterclockwise|demonstrate a left turn",
               "turn to the left", "I will turn to my left."),
 "turn_right": ("turn right|rotate right|turn to your right|pivot to the right|pivot right|rotate clockwise|demonstrate a right turn",
                "turn to the right", "I will turn to my right."),
 "still": ("stay still|stand still|keep your feet and arms still|remain standing|hold still|stand quietly",
           "stand quietly", "I will remain standing."),
}
ASK = ["Explain {}","What is {}?","Tell me about {}","Describe {}","How would you explain {} to a class?",
       "Teach me about {}","Can you briefly explain {}?","I have a question about {}","Define {} in simple terms",
       "What does {} mean?","Give me a short lesson on {}","Say a sentence about {}","Could you explain {}?",
       "How does {} work?","Walk me through {}","Help me understand {}","Talk about {}","Briefly discuss {}",
       "What does {} measure?","What do we use {} for?","How would you describe {}?","Remind me what {} means"]
PREFIX = ["", "", "", "Please ", "Professor, ", "For our lab, ", "Could you ", "Robot, ", "For the class, ", "Instructor, "]
CONNECT = [" and ", " then ", ". Also, ", " while you ", ", and please ", " and also ", ". Next, ", " and at the same time "]

def example(rng):
    lesson = rng.choice(list(LESSONS))
    action = rng.choice(list(MOTIONS))
    topic = rng.choice(LESSONS[lesson][0].split("|"))
    answer = rng.choice(LESSONS[lesson][1])
    ask = rng.choice(ASK).format(topic).rstrip("?")
    move = rng.choice(MOTIONS[action][0].split("|"))
    mode = rng.random()
    if mode < .36:
        prompt = ask + rng.choice(CONNECT) + move
    elif mode < .63:
        prompt = move + rng.choice([" and "," while you "," then "," and, as you do, "]) + ask.lower()
    elif mode < .80:
        prompt,answer = move,MOTIONS[action][2]
    elif mode < .97:
        prompt,action = ask,"explain"
    elif mode < .99:
        prompt,answer,action = rng.choice(["hello","hi professor","hello there","greet the class","say hello"]), "Hello! I am ready for our robotics lab.", "wave_right"
    else:
        prompt,answer,action = rng.choice(["What is the weather tomorrow?","Book a flight for me","What is my password?","Can you order pizza?"]), "I can help with robotics concepts and humanoid demonstrations.", "still"
    prompt = (rng.choice(PREFIX) + prompt + rng.choice(["",".","?"," please",". Thanks!"])).strip()
    return prompt, answer, ("gesture along with the spoken explanation" if action=="explain" else MOTIONS[action][1])
