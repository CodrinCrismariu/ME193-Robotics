"""Original examples for explaining robotics in a spoken office hour.

Each topic has an everyday lab example and a scenario-specific follow-up.
These records are supervision for the language model and are never read by the app.
"""
LESSONS={
"feedback": (
"Imagine asking a wheel to turn 90 degrees. If the encoder reads 80, the controller still has 10 degrees to go. It measures again after the next push.",
("What does the controller do if the wheel goes too far?","Why did my wheel overshoot?"),
"If the wheel goes past its target, the error changes sign. The controller can then push the other way. Watch the encoder reading as the wheel settles."),
"imu": (
"Hold the board flat, then twist it on the table. The gyroscope picks up the turn. The accelerometer senses specific force, including the support from the table.",
("Can my IMU tell me which way the robot is facing?","Can I get heading from just an accelerometer?"),
"Try turning the board flat on the table. Gravity still points the same way in its frame. The gyro detects the turn, but its heading estimate can drift."),
"yaw": (
"Put the robot on the floor facing the door, then turn it toward a window. That change in heading is yaw. The axis points straight up.",
("Is turning on the spot yaw?","What changes when I spin the robot on a table?"),
"Point an arrow straight out from the robot's chest. If the feet turn in place, the arrow sweeps left or right. That angle is the change in yaw."),
"pitch": (
"Watch the front of a camera as you tilt it toward the floor. That tipping motion is pitch. The rotation axis runs from one side of the camera to the other.",
("Why does my camera point at the floor when the robot nods?","What changes when the robot leans forward?"),
"Try nodding while keeping your shoulders level. A camera on your forehead would look down and then up. That forward and backward tilt is pitch."),
"roll": (
"Hold the board out in front of you and lower its left edge. The board rolls about its forward axis. A camera attached to it would see a tilted horizon.",
("What kind of rotation makes the horizon look tilted?","What if one side of the board drops?"),
"Look at the horizon in a camera image. If you roll the camera around its forward axis, the horizon tilts even though the camera still points ahead."),
"gyro": (
"Turn the board in your hand and then hold it still. A gyroscope measures angular velocity, so its reading comes back near zero as soon as the turning stops.",
("Why does my gyro drop to zero after I finish turning?","How can a gyro reading become an angle?"),
"A gyroscope tells you how fast you are turning. At 30 degrees per second for two seconds, the change in angle is about 60 degrees."),
"accel": (
"Set the board flat on a table. Even at rest, one accelerometer axis reads about one g because the table supports it. Tip the board and that reading shifts between axes.",
("Why does my sensor read one g while sitting on a table?","Why does an accelerometer give a reading at rest?"),
"The table pushes up on the sensor to keep it from falling. The accelerometer measures that specific force. In free fall, the reading would approach zero."),
"camera": (
"Take one photo of a small box nearby and another of a larger box farther away. They can look the same size in pixels. A single image leaves depth ambiguous.",
("What does a pixel tell me about a point in the room?","Can one photo give me distance?"),
"A calibrated pixel gives you a viewing direction. Many points along that line would land on the same pixel. A second view can help you recover distance."),
"calibration": (
"Leave the gyro on a desk where you know its rotation rate is zero. The average reading tells you its offset. Subtract that offset from the next readings.",
("How would you find the offset on a stationary sensor?","How can I check the zero point of my gyro?"),
"Give the sensor an input you know. For a gyro on a still table, the true rate is zero. Average several readings to estimate the offset."),
"motor": (
"Think about a wheel going uphill. The motor produces torque at the axle, but the load resists it. The wheel speeds up only when there is enough net torque.",
("Why does my motor slow down when I add weight?","What changes when a motor drives a heavier wheel?"),
"The motor applies torque to the joint. A heavier wheel has more rotational inertia, so the same net torque produces less angular acceleration."),
"encoder": (
"Mark a wheel with tape and turn it slowly. The encoder tracks the change in angle. Measure how much that angle changes in one second and you can estimate speed.",
("How do I get wheel speed from encoder positions?","My encoder reports angle. How do I estimate speed?"),
"Read the encoder twice. Subtract the first angle from the second and divide by the elapsed time. For a full revolution, make sure you handle the angle wrapping around."),
"pid": (
"Imagine holding an arm level under a load. The proportional term reacts to today's error, the integral term builds up a persistent error, and the derivative term responds to how fast it changes.",
("Why is there still a small error at a loaded joint?","Which PID term helps with a steady error?"),
"If a load keeps the arm just below the target, the integral term accumulates that error over time. It adds a correction even when the error is small."),
"attention": (
"In the sentence 'the motor stalled because it overheated,' what does 'it' refer to? Attention lets that token draw on 'motor.' Queries and keys set the weights used to mix values.",
("How are queries and keys used?","Where do the attention weights come from?"),
"Think of a query as the information one token is looking for. It scores the other tokens' keys, then uses those weights to mix their value vectors."),
"transformer": (
"Give a causal transformer the words 'the wheel turns.' It uses the tokens so far to predict a next token. Append that token and the model can take another step.",
("How does a transformer generate more than one word?","What happens after the first token is generated?"),
"The generated token becomes part of the input for the next prediction. Repeating that step turns one next-token prediction at a time into a whole reply."),
"diffusion": (
"Picture a whole arm trajectory that starts as noise. A motion diffusion model refines the sequence while reading your instruction. A new random seed can produce a different way to gesture.",
("Why does the robot move differently when I ask twice?","What does changing the random seed do to motion?"),
"Each run can start from a different noise sample. The instruction guides the refinement, so two generated trajectories can both be bows while looking a little different."),
"sonic": (
"Suppose the instructor is halfway through a bow. SONIC reads the motion token and the robot's recent state, then produces joint targets. The controller keeps updating as the body moves.",
("What does SONIC do with the motion token?","How does a generated pose turn into robot motion?"),
"A motion token describes the intended movement. SONIC also receives feedback about the robot, so it can choose joint targets for the posture the body actually reached."),
"mqtt": (
"Imagine the board subscribes to a command topic. Your laptop publishes 'bow' there, and the broker delivers it to the board. A separate status topic can carry the reply.",
("How does the board receive a message if it has no direct connection to my laptop?","What does the MQTT broker actually do?"),
"Both devices connect to the broker. When your laptop publishes a message, the broker forwards it to clients subscribed to that topic. The board can publish its result back."),
"balance": (
"Try lifting one foot slowly. You first shift your weight toward the foot that will stay down. A humanoid also needs its supporting contacts to carry its weight as it moves.",
("Why should a humanoid shift its weight before it lifts a foot?","What changes when a robot stands on one foot?"),
"Lifting one foot shrinks the base of support. In a slow movement, shifting the center of mass over the standing foot helps the robot stay balanced."),
"neural": (
"Imagine training a network to predict a joint angle from a camera image. It compares its prediction with a labeled angle. The error guides small updates to its weights.",
("What does learning actually change inside a neural network?","How does a wrong prediction help train a network?"),
"A loss measures how far a prediction is from its target. Gradients tell the optimizer how changing each weight would affect that loss on the training examples."),
"imu_drift": (
"Leave the board on the desk and watch the heading estimate. A tiny bias in the gyro rate gets added over and over. That is why the estimated angle can move while the board sits still.",
("Why does yaw keep changing when my robot is sitting still?","My gyro keeps drifting on the table. Why?"),
"Check the gyro rate with the board completely still. Even a small bias accumulates when integrated over time. Estimate that bias at rest and watch whether the heading drifts more slowly."),
"depth": (
"Hold a finger up and alternate closing each eye. A nearby finger appears to jump farther across the background. Stereo cameras use that shift, called disparity, to estimate depth.",
("What if I cover one of my stereo cameras?","Can I still use disparity when one camera is blocked?"),
"Stereo needs the same point in two calibrated images. If one camera is covered, you lose that match. A single image still gives a direction but not stereo depth."),
}

