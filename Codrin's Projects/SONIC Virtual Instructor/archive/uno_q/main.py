"""UNO Q Linux entry point. The companion workstation runs the motion policy."""
from arduino.app_utils import App
from mqtt_service import DEFAULT_BROKER, Service

service=Service("planner","codrin",DEFAULT_BROKER,video=False,matrix="bridge")
App.run(user_loop=service.serve)

