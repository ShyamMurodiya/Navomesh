"""
Work Order Generator: Creates structured maintenance work orders from machine data.
"""
from __future__ import annotations
import uuid
from datetime import datetime, timedelta
from typing import Dict, Any

# ── Tool & safety templates per machine type ──────────────────────────────────
MACHINE_TEMPLATES: Dict[str, Dict] = {
    "CNC Milling": {
        "tools": "Torque wrench, Spindle gauge, Tool preset instrument, Coolant refiller, Air gun",
        "safety": [
            "1. LOTO (Lockout/Tagout) all energy sources before work.",
            "2. Wear safety glasses and cut-resistant gloves.",
            "3. Verify spindle is completely stopped before touching.",
            "4. Remove all cutting tools before cleaning.",
        ],
        "time_h": 3.0,
        "technician_level": "Level-3 CNC Specialist",
    },
    "CNC Lathe": {
        "tools": "Chuck key, Tool holder, Micrometer, Coolant pump tool, Levelling gauge",
        "safety": [
            "1. LOTO all energy sources.",
            "2. Ensure chuck guard is in place.",
            "3. Never reach across a rotating chuck.",
            "4. Use barrier cream and gloves when handling coolant.",
        ],
        "time_h": 2.5,
        "technician_level": "Level-3 CNC Specialist",
    },
    "Hydraulic Press": {
        "tools": "Hydraulic pressure gauge, Seal replacement kit, Torque wrench, Oil drain pan",
        "safety": [
            "1. Depressurize system fully before work (0 bar confirmed).",
            "2. Wear splash-proof goggles for oil work.",
            "3. Never work under raised press without safety blocks.",
            "4. Check oil temperature before seal replacement (<40°C).",
        ],
        "time_h": 2.0,
        "technician_level": "Level-2 Hydraulics Technician",
    },
    "Conveyor Belt": {
        "tools": "Belt tensioner, Alignment laser, Belt punch, Coupling tool, Grease gun",
        "safety": [
            "1. LOTO motor before any belt work.",
            "2. Never reach into nip points.",
            "3. Clear all personnel from belt path before testing.",
            "4. Use push-stick to guide belt during tensioning.",
        ],
        "time_h": 1.5,
        "technician_level": "Level-2 Mechanical Technician",
    },
    "Industrial Robot": {
        "tools": "Teach pendant, Servo calibration tool, Multimeter, Joint lubrication kit",
        "safety": [
            "1. Enable teach-mode with reduced speed (≤250mm/s).",
            "2. Clear robot workspace of all personnel.",
            "3. Wear hard hat and high-vis vest.",
            "4. Only trained robot technicians to enter cell.",
        ],
        "time_h": 4.0,
        "technician_level": "Level-4 Robotics Engineer",
    },
    "Air Compressor": {
        "tools": "Pressure gauge, Filter wrench, Oil dipstick, Belt tension tool",
        "safety": [
            "1. Fully depressurize tank before servicing.",
            "2. Wear hearing protection (>85dB zone).",
            "3. Do not open pressure vessel while hot.",
            "4. Ground compressor against static discharge.",
        ],
        "time_h": 1.5,
        "technician_level": "Level-2 Mechanical Technician",
    },
    "Welding Robot": {
        "tools": "Tip replacement tool, Wire feed calibrator, Shielding gas analyser, Weld gauge",
        "safety": [
            "1. Purge welding torch completely before inspection.",
            "2. Wear auto-darkening welding helmet.",
            "3. Ensure ventilation is active before welding tests.",
            "4. Check shielding gas connections for leaks.",
        ],
        "time_h": 2.0,
        "technician_level": "Level-3 Welding Specialist",
    },
    "Centrifugal Pump": {
        "tools": "Seal puller, Impeller spanner, Vibration analyser, Coupling alignment tool",
        "safety": [
            "1. Close inlet/outlet valves before disassembly.",
            "2. Drain pump casing fully.",
            "3. Wear chemical-resistant gloves if handling process fluid.",
            "4. Check for cavitation damage before reinstating.",
        ],
        "time_h": 1.5,
        "technician_level": "Level-2 Mechanical Technician",
    },
    "Laser Cutter": {
        "tools": "Lens cleaning kit, Focal length gauge, Alignment mirror, N2 purge line",
        "safety": [
            "1. Switch to Class-1 safe mode before optics work.",
            "2. Wear wavelength-specific laser safety goggles.",
            "3. Purge assist gas lines before disconnecting.",
            "4. Never look into laser aperture.",
        ],
        "time_h": 2.0,
        "technician_level": "Level-4 Laser Technician",
    },
    "Injection Molding": {
        "tools": "Barrel thermometer, Nozzle torque wrench, Purge compound, Mold release spray",
        "safety": [
            "1. Allow barrel to cool to <80°C before nozzle work.",
            "2. Wear heat-resistant gloves and face shield.",
            "3. Do not open mold while injection unit is pressurized.",
            "4. Use lifter hooks for mold weights >25kg.",
        ],
        "time_h": 5.0,
        "technician_level": "Level-3 Process Technician",
    },
    "Surface Grinder": {
        "tools": "Wheel dresser, Magnetic chuck tester, Coolant flow gauge, Wheel balancer",
        "safety": [
            "1. Inspect grinding wheel for cracks before mounting.",
            "2. Run wheel at idle for 1 minute before grinding.",
            "3. Wear full-face shield and hearing protection.",
            "4. Keep wheel guard closed at all times.",
        ],
        "time_h": 2.5,
        "technician_level": "Level-2 Machinist",
    },
    "Drill Press": {
        "tools": "Chuck key, Drill bit gauge, Coolant brush, Table locking wrench",
        "safety": [
            "1. Secure workpiece with clamps — never hold by hand.",
            "2. Lower drill speed when drilling through metals.",
            "3. Clear chips with brush, not hands.",
            "4. Return quill to upper position after use.",
        ],
        "time_h": 1.0,
        "technician_level": "Level-1 Operator",
    },
}

DEFAULT_TEMPLATE = {
    "tools": "Standard maintenance toolkit, Multimeter, PPE kit",
    "safety": [
        "1. Perform LOTO before work.",
        "2. Wear appropriate PPE.",
        "3. Verify machine is fully stopped.",
    ],
    "time_h": 2.0,
    "technician_level": "Level-2 Technician",
}


def generate_work_order(
    machine_id: str,
    machine_name: str,
    machine_type: str,
    risk_level: str,
    failure_type: str,
    location: str,
    language: str = "English",
) -> Dict[str, Any]:
    """
    Generate a structured work order for a given machine.

    Returns:
        dict with work_order_id, machine info, tools, safety_steps,
        technician, time_estimate, reference_notes
    """
    tmpl = MACHINE_TEMPLATES.get(machine_type, DEFAULT_TEMPLATE)

    # Urgency modifier
    urgency_map = {
        "High":   "IMMEDIATE – within 2 hours",
        "Medium": "URGENT – within 24 hours",
        "Low":    "PLANNED – next maintenance window",
    }
    urgency = urgency_map.get(risk_level, "PLANNED – next maintenance window")

    created_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    due_by = (
        datetime.now() + timedelta(hours=2)   if risk_level == "High"
        else datetime.now() + timedelta(hours=24) if risk_level == "Medium"
        else datetime.now() + timedelta(days=7)
    ).strftime("%Y-%m-%d %H:%M")

    notes_en = (
        f"This work order was triggered by detected '{failure_type}' pattern. "
        f"Previous maintenance history should be consulted. "
        f"Record all sensor readings before and after maintenance in the maintenance log."
    )
    notes_hi = (
        f"यह कार्य आदेश '{failure_type}' पैटर्न की पहचान के कारण जारी किया गया है। "
        f"पिछले रखरखाव इतिहास की समीक्षा करें। "
        f"रखरखाव से पहले और बाद के सभी सेंसर रीडिंग लॉग करें।"
    )

    wo = {
        "work_order_id":    f"WO-{uuid.uuid4().hex[:8].upper()}",
        "created_at":       created_at,
        "due_by":           due_by,
        "machine_id":       machine_id,
        "machine_name":     machine_name,
        "machine_type":     machine_type,
        "location":         location,
        "risk_level":       risk_level,
        "failure_type":     failure_type,
        "urgency":          urgency,
        "technician":       tmpl["technician_level"],
        "tools":            tmpl["tools"],
        "safety_steps":     "\n".join(tmpl["safety"]),
        "time_estimate":    f"{tmpl['time_h']} hours",
        "reference_notes":  notes_hi if language == "Hindi" else notes_en,
        "status":           "Open",
    }
    return wo
