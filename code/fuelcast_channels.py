"""Channel lists of the FuelCast ship telemetry dataset (Hugging Face: krohnedigital/FuelCast) used by
prep_fuelcast.py. FuelCast is licensed CC BY-NC-ND 4.0 and is not redistributed here."""

# machinery (health) channels across all three vessels; each ship uses the
# subset it actually has (generator engines, main engines, engine rooms, propellers)
MACHINERY = [
    "Consumer_GeneratorEngine1_RotationSpeed", "Consumer_GeneratorEngine1_ShaftPower",
    "Consumer_GeneratorEngine2_RotationSpeed", "Consumer_GeneratorEngine2_ShaftPower",
    "Consumer_GeneratorEngine3_RotationSpeed", "Consumer_GeneratorEngine3_ShaftPower",
    "Consumer_GeneratorEngine4_RotationSpeed", "Consumer_GeneratorEngine4_ShaftPower",
    "Consumer_GeneratorEngine5_RotationSpeed", "Consumer_GeneratorEngine5_ShaftPower",
    "Consumer_MainEnginePort_RotationSpeed", "Consumer_MainEnginePort_ShaftPower",
    "Consumer_MainEngineStarboard_RotationSpeed", "Consumer_MainEngineStarboard_ShaftPower",
    "Consumer_EngineRoom1_RotationSpeed", "Consumer_EngineRoom1_ShaftPower",
    "Consumer_EngineRoom2_RotationSpeed", "Consumer_EngineRoom2_ShaftPower",
    "Propeller_Port_RotationSpeed", "Propeller_Port_ShaftPower", "Propeller_Port_ShaftTorque",
    "Propeller_Starboard_RotationSpeed", "Propeller_Starboard_ShaftPower",
    "Propeller_Starboard_ShaftTorque",
]
# environment + OPERATIONAL covariates (operation: speed, draft -> machinery load)
COVARIATES = [
    "Weather_WaveHeight", "Weather_WindSpeed10M", "Weather_Temperature2M",
    "Weather_SurfacePressure", "Environment_SeaFloorDepth",
    "Ship_SpeedOverGround", "Ship_SpeedThroughWater", "Ship_DraftAft", "Ship_DraftFore",
]
