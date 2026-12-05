"""Writes eval/golden.jsonl from the compact table below.

Kept in the repository so the golden set can be reviewed and amended as data, then regenerated.
Run `orbitdocs eval validate` afterwards: it re-checks every quote and page against the PDFs.
Pages are 1-based PDF pages (the page number your PDF viewer shows, not the printed folio).
"""

from __future__ import annotations

import json
from pathlib import Path

# (id, type, question, [gold, ...], [key facts; "a|b" = alternatives], reference)
# gold = (doc, page, quote) or (doc, page, quote, [(doc, page, quote), ...]); the optional list
# holds other pages that state the same fact, any of which satisfies the passage.
# Document ids are those of config/corpus.toml: cds, cubesat101, soa2026, lspreq317, proposers,
# lessons, gsfc8007, jspoc.
CDS = [
    (
        "cds-01",
        "numeric",
        "What is the maximum mass of a 3U CubeSat according to the CubeSat Design Specification?",
        [("cds", 12, "3U 6.00 6U 12.00 12U 24.00")],
        ["6 kg|6.00 kg|6 kilogram"],
        "A 3U CubeSat may have a mass of up to 6.00 kg (CDS Table 1).",
    ),
    (
        "cds-02",
        "numeric",
        "What range of center of gravity along the Z axis is acceptable for a 6U CubeSat?",
        [("cds", 12, "6U + 4.5 cm / -4.5 cm + 2 cm / -2 cm + 7 cm / -7 cm")],
        ["7 cm"],
        "The CG of a 6U CubeSat must lie within +7 cm / -7 cm of the geometric center along Z (CDS Table 2).",
    ),
    (
        "cds-03",
        "numeric",
        "What minimum width must the rails of a CubeSat have?",
        [
            (
                "cds",
                11,
                "Rails shall have a minimum width of 8.5mm measured from the edge of the rail to the first protrusion on each face",
            )
        ],
        ["8.5 mm"],
        "Rails shall be at least 8.5 mm wide, measured from the rail edge to the first protrusion (CDS 2.2.5).",
    ),
    (
        "cds-04",
        "numeric",
        "How far may components on the sides of the CubeSat protrude beyond the plane of the rail?",
        [
            (
                "cds",
                11,
                "shall protrude farther than 6.5 mm normal to the surface from the plane of the rail",
            )
        ],
        ["6.5 mm"],
        "No more than 6.5 mm normal to the surface from the plane of the rail (CDS 2.2.3).",
    ),
    (
        "cds-05",
        "numeric",
        "What surface roughness is recommended for CubeSat rails?",
        [("cds", 12, "Rails should have a surface roughness less than 1.6 µm")],
        ["1.6 µm|1.6 micrometer|1.6 micron"],
        "Rails should have a surface roughness below 1.6 µm (CDS 2.2.6).",
    ),
    (
        "cds-06",
        "numeric",
        "How long must deployables such as antennas and solar panels wait before deploying after ejection from the dispenser?",
        [
            (
                "cds",
                15,
                "shall wait to deploy a minimum of 30 minutes after the CubeSat's deployment switch(es) are activated during dispenser ejection",
            )
        ],
        ["30 minutes"],
        "A minimum of 30 minutes after the deployment switches are activated (CDS 2.4.4).",
    ),
    (
        "cds-07",
        "numeric",
        "How soon after on-orbit deployment may a CubeSat start to transmit?",
        [
            (
                "cds",
                15,
                "CubeSats shall not generate or transmit a signal earlier than 45 minutes after on-orbit deployment",
            )
        ],
        ["45 minutes"],
        "Not earlier than 45 minutes after on-orbit deployment (CDS 2.4.5).",
    ),
    (
        "cds-08",
        "factual",
        "How many independent RF inhibits must a CubeSat have?",
        [
            (
                "cds",
                14,
                "The CubeSat shall have at least three independent RF inhibits to prohibit inadvertent RF transmission",
                [
                    (
                        "lspreq317",
                        9,
                        "at least 3 independent inhibits to prevent inadvertent RF transmission",
                    ),
                    (
                        "lspreq317",
                        2,
                        "Update 6.2.11 to 3 inhibits for RF Transmission",
                    ),
                ],
            )
        ],
        ["three|3 independent|3 rf"],
        "At least three independent RF inhibits (CDS 2.3.7).",
    ),
    (
        "cds-09",
        "numeric",
        "What total mass loss and collected volatile condensable material limits apply to CubeSat materials?",
        [
            (
                "cds",
                10,
                "CubeSats materials shall have a Total Mass Loss (TML) of less than or equal to 1.0 %",
            ),
            (
                "cds",
                10,
                "Collected Volatile Condensable Material (CVCM) of less than or equal to 0.1%",
            ),
        ],
        ["1.0", "0.1"],
        "TML of at most 1.0 % and CVCM of at most 0.1 % (CDS 2.1.7).",
    ),
    (
        "cds-10",
        "definition",
        "What does the word 'shall' mean in the CubeSat Design Specification?",
        [
            (
                "cds",
                9,
                "Shall is used to denote requirements that must be met and will need formal verification",
            )
        ],
        ["must be met", "formal verification"],
        "'Shall' denotes requirements that must be met and need formal verification (CDS 1.6.1).",
    ),
    (
        "cds-11",
        "acronym",
        "What does RBF stand for?",
        [
            (
                "cds",
                6,
                "RBF Remove Before Flight",
                [
                    ("cubesat101", 66, "Remove Before Flight (RBF) pin"),
                    ("cubesat101", 75, "The Remove Before Flight (RBF) pin is a physical object"),
                ],
            )
        ],
        ["Remove Before Flight"],
        "RBF stands for Remove Before Flight.",
    ),
    (
        "cds-12",
        "acronym",
        "What does CVCM stand for in the CubeSat Design Specification?",
        [
            (
                "cds",
                5,
                "CVCM Collected Volatile Condensable Mass",
                [("cds", 10, "Collected Volatile Condensable Material (CVCM)")],
            )
        ],
        ["Collected Volatile Condensable"],
        "CVCM is Collected Volatile Condensable Mass (Material).",
    ),
    (
        "cds-13",
        "factual",
        "Where must the RBF pin and umbilical connectors be located if the dispenser provides access ports?",
        [
            (
                "cds",
                14,
                "The RBF pin and all CubeSat umbilical connectors shall be within the designated access port locations if available on the CubeSat's dispenser",
            )
        ],
        ["access port"],
        "Within the designated access port locations of the dispenser (CDS 2.3.4).",
    ),
    (
        "cds-14",
        "numeric",
        "With how much energy may any CubeSat component re-enter the atmosphere?",
        [("cds", 15, "Any CubeSat component shall re-enter with energy less than 15 Joules")],
        ["15 J|15 joule"],
        "Less than 15 Joules (CDS 2.4.3.1).",
    ),
    (
        "cds-15",
        "table_lookup",
        "Which organization makes the P-POD dispenser and what CubeSat size does it carry?",
        [("cds", 21, "P-POD Cal Poly Rail 3U")],
        ["Cal Poly", "3U|three U|three Us"],
        "The P-POD is made by Cal Poly and carries a 3U CubeSat on rails.",
    ),
    (
        "cds-16",
        "numeric",
        "What maximum force and minimum stroke are suggested for a CubeSat separation spring?",
        [
            (
                "cds",
                13,
                "select a separation spring with a max force less than 6.7 N (1.5 lbf) but with a stroke length greater than 2.5 mm",
            )
        ],
        ["6.7 N", "2.5 mm"],
        "A maximum force below 6.7 N with a stroke longer than 2.5 mm (CDS 2.2.14.1).",
    ),
    (
        "cds-17",
        "factual",
        "Is shock testing normally required for CubeSats?",
        [("cds", 16, "Shock testing is typically not required for CubeSats")],
        ["not required|typically not"],
        "Shock testing is typically not required, unless the Launch Provider defines it (CDS 3.3).",
    ),
    (
        "cds-18",
        "factual",
        "Can a timer count as one of the independent RF inhibits?",
        [
            (
                "cds",
                15,
                "A timer is not considered an independent inhibit",
                [
                    ("cubesat101", 66, "A timer is not considered an independent inhibit"),
                    ("cubesat101", 74, "A timer is not considered an independent inhibit"),
                ],
            )
        ],
        ["timer is not|timers are not|timer does not|timers do not|cannot|no"],
        "No. A timer is not considered an independent inhibit (CDS 2.3.7.2).",
    ),
    (
        "cds-19",
        "factual",
        "Why must aluminum rails and standoffs that touch the dispenser be hard anodized?",
        [("cds", 13, "shall be hard anodized to prevent any cold welding within the dispenser")],
        ["cold welding"],
        "To prevent cold welding within the dispenser (CDS 2.2.13).",
    ),
    (
        "cds-20",
        "factual",
        "Which requirements take precedence once a CubeSat has been manifested on a launch: the CDS or the launch provider's?",
        [
            (
                "cds",
                9,
                "After a CubeSat is manifested on a launch, the Launch Provider requirements supersede the CDS requirements",
            )
        ],
        ["Launch Provider"],
        "The Launch Provider's requirements supersede the CDS (CDS 1.4).",
    ),
]

C101 = [
    (
        "c101-01",
        "factual",
        "When does the CubeSat Launch Initiative solicit proposals each year, and when are they due?",
        [
            (
                "cubesat101",
                11,
                "Each year—typically in early August—the CSLI solicits proposals through an Announcement of Partnership Opportunity (AoPO)",
                [("proposers", 4, "The announcement is released each August")],
            ),
            (
                "cubesat101",
                11,
                "proposals are typically due in November of that same year",
                [
                    (
                        "cubesat101",
                        25,
                        "the AoPO is posted in early August and the proposals are due in November",
                    )
                ],
            ),
        ],
        ["August", "November"],
        "Proposals are solicited in early August and are due in November.",
    ),
    (
        "c101-02",
        "definition",
        "What is a 1U CubeSat and roughly how heavy is it?",
        [
            (
                "cubesat101",
                12,
                "A 1U CubeSat is a 10 cm cube with a mass of approximately 1 to 1.33 kg",
            )
        ],
        ["10 cm", "1.33 kg"],
        "A 1U CubeSat is a 10 cm cube of about 1 to 1.33 kg.",
    ),
    (
        "c101-03",
        "numeric",
        "How long before the scheduled launch date does mission coordination begin?",
        [
            (
                "cubesat101",
                27,
                "Mission coordination will begin about 18 months before the scheduled launch date",
            )
        ],
        ["18 months"],
        "About 18 months before the scheduled launch date.",
    ),
    (
        "c101-04",
        "factual",
        "How is the mission coordination kickoff meeting held?",
        [("cubesat101", 27, "the kickoff will be conducted over the phone as a teleconference")],
        ["teleconference|telecon|phone"],
        "As a teleconference; no travel is needed.",
    ),
    (
        "c101-05",
        "numeric",
        "How soon after being manifested should a CubeSat developer submit the licensing application?",
        [
            (
                "cubesat101",
                28,
                "preferably within 30 days after your CubeSat gets manifested or earlier",
                [
                    (
                        "cubesat101",
                        57,
                        "preferably within 30 days after your CubeSat is manifested or earlier",
                    )
                ],
            )
        ],
        ["30 days"],
        "Preferably within 30 days after the CubeSat is manifested, or earlier.",
    ),
    (
        "c101-06",
        "factual",
        "What is the risk of not having all licenses before the final delivery date to the integrator?",
        [("cubesat101", 28, "you risk your CubeSat being demanifested from the mission")],
        ["demanifested|demanifest|bumped"],
        "The CubeSat risks being demanifested and bumped from the launch.",
    ),
    (
        "c101-07",
        "procedure",
        "When must a developer contact NOAA about a license?",
        [
            (
                "cubesat101",
                29,
                "operate a non–Government owned U.S. CubeSat with an imager must contact the National Oceanic and Atmospheric Administration (NOAA)",
                [
                    ("cubesat101", 49, "you must contact NOAA"),
                    ("cubesat101", 59, "you must obtain a remote sensing license from NOAA"),
                ],
            )
        ],
        ["imager|camera|imaging", "NOAA"],
        "When the non-Government U.S. CubeSat carries an imager or camera, to learn whether a remote sensing license is needed.",
    ),
    (
        "c101-08",
        "procedure",
        "When should a frequency coordination request be sent to the IARU?",
        [
            (
                "cubesat101",
                53,
                "Immediately after the CubeSat is manifested, if not earlier, a frequency coordination request should be sent to the IARU",
            )
        ],
        ["manifested", "IARU"],
        "Immediately after the CubeSat is manifested, if not earlier.",
    ),
    (
        "c101-09",
        "factual",
        "What happens if a developer uses a battery that is not UL listed?",
        [
            (
                "cubesat101",
                24,
                "If you use a battery without the UL certification or try to make your own battery, the launch provider will require you to perform extra testing",
            )
        ],
        ["extra testing|additional testing"],
        "The launch provider will require extra testing to prove the battery's robustness.",
    ),
    (
        "c101-10",
        "factual",
        "Why is a thermal vacuum bakeout performed?",
        [
            (
                "cubesat101",
                70,
                "This bakeout is required on almost all missions, primarily to allow the CubeSat's materials to outgas any possible contaminants before the actual launch",
                [
                    (
                        "cds",
                        16,
                        "Thermal vacuum bakeout shall be performed to ensure proper outgassing of components",
                    )
                ],
            )
        ],
        ["outgas|outgassing|out gassing"],
        "To let the CubeSat's materials outgas contaminants before launch.",
    ),
    (
        "c101-11",
        "factual",
        "Can TVAC cycling be done instead of the thermal vacuum bakeout?",
        [
            (
                "cubesat101",
                71,
                "Cycle testing is completely different from bakeout testing and cannot be performed in place of your bakeout",
            )
        ],
        ["cannot|not a substitute|no"],
        "No. Cycle testing is different from bakeout testing and cannot replace the bakeout.",
    ),
    (
        "c101-12",
        "procedure",
        "What is not allowed after Day In The Life (DITL) testing is complete, and why?",
        [
            (
                "cubesat101",
                68,
                "After you've completed the DITL testing, you are not allowed to change any piece of code in the software for any reason",
            )
        ],
        ["not allowed|cannot|no changes", "invalidate|retest"],
        "No software code may be changed; doing so invalidates the test and requires a retest and new report.",
    ),
    (
        "c101-13",
        "procedure",
        "How is a Day In The Life test started?",
        [
            (
                "cubesat101",
                68,
                "you will start by removing the RBF pin with the separation switch(es) depressed",
            )
        ],
        ["RBF pin", "separation switch"],
        "By removing the RBF pin with the separation switch(es) depressed, as if inside the dispenser.",
    ),
    (
        "c101-14",
        "factual",
        "Who generates the Orbital Debris Assessment Report for CSLI CubeSats?",
        [
            (
                "cubesat101",
                41,
                "NASA will be responsible for ensuring that all CSLI CubeSats comply with NASA orbital debris mitigation requirements and will generate the Orbital Debris Assessment Report",
                [
                    ("cubesat101", 43, "will generate the Orbital Debris Assessment Report"),
                    ("cubesat101", 44, "will generate the Orbital Debris Assessment Report"),
                    ("cubesat101", 45, "will generate the Orbital Debris Assessment Report"),
                    ("cubesat101", 46, "will generate the Orbital Debris Assessment Report"),
                    ("cubesat101", 62, "ODAR document will be generated by NASA LSP"),
                ],
            )
        ],
        ["NASA"],
        "NASA generates the ODAR for all CSLI CubeSats.",
    ),
    (
        "c101-15",
        "definition",
        "What is a mission integrator?",
        [
            (
                "cubesat101",
                27,
                "The missions that CSLI sponsors will typically include a mission integrator, who is responsible for the coordination",
            )
        ],
        ["coordination|coordinates|coordinating"],
        "The party responsible for coordinating the mission, assigned once a launch opportunity is identified.",
    ),
    (
        "c101-16",
        "definition",
        "What counts as an anomaly during CubeSat testing?",
        [
            (
                "cubesat101",
                67,
                "An anomaly is anything that affects the ability of your hardware to meet the requirements",
            )
        ],
        ["meet the requirements|meet requirements"],
        "Anything that affects the hardware's ability to meet the requirements.",
    ),
    (
        "c101-17",
        "numeric",
        "How long can the mission operations phase last in the CubeSat development timeline?",
        [("cubesat101", 18, "Mission Operations (variable, up to 20 years)")],
        ["20 years"],
        "It is variable, up to 20 years.",
    ),
]

SOA = [
    (
        "soa-01",
        "numeric",
        "What main battery bus voltage and regulated outputs do traditional small spacecraft power systems use?",
        [
            (
                "soa2026",
                66,
                "Traditional small spacecraft EPS operate with a main battery bus voltage of 8.2 V and provide regulated outputs at 5.0 V and 3.3 V",
            )
        ],
        ["8.2 V", "5.0 V|5 V", "3.3 V"],
        "A main battery bus of 8.2 V with regulated 5.0 V and 3.3 V outputs.",
    ),
    (
        "soa-02",
        "numeric",
        "What share of nanosatellite and SmallSat form factors carry solar panels and rechargeable batteries?",
        [
            (
                "soa2026",
                47,
                "more than 90% of all nanosatellite/SmallSat form factors equipped with solar panels and rechargeable batteries",
            )
        ],
        ["90"],
        "More than 90 %.",
    ),
    (
        "soa-03",
        "factual",
        "Which primary battery type is now considered a legacy system?",
        [("soa2026", 58, "silver-zinc batteries are now considered legacy systems")],
        ["silver-zinc|silver zinc"],
        "Silver-zinc batteries.",
    ),
    (
        "soa-04",
        "numeric",
        "What maximum post-mission orbital lifetime was established for all U.S. spacecraft?",
        [
            (
                "soa2026",
                430,
                "a maximum 25-year post-mission orbital lifetime (no longer than 30 years after launch or relocation to a graveyard orbit for safe storage) was established for all U.S. spacecraft",
                [
                    (
                        "soa2026",
                        428,
                        "within a maximum of 25 years after the completion of their mission",
                    )
                ],
            )
        ],
        ["25 year"],
        "25 years after the mission (no longer than 30 years after launch).",
    ),
    (
        "soa-05",
        "factual",
        "What disposal options does the FAA proposal give commercial launch operators for rocket upper stages?",
        [
            (
                "soa2026",
                431,
                "requiring disposal of their rocket upper stages by performing a controlled reentry within 30 days after mission completion",
            )
        ],
        ["30 day", "controlled reentry|controlled re entry"],
        "Controlled reentry, a graveyard orbit or Earth-escape trajectory (each within 30 days), active removal within five years, or uncontrolled disposal within 25 years.",
    ),
    (
        "soa-06",
        "factual",
        "How many reaction wheels give full three-axis control, and what configuration is used when redundancy is not affordable?",
        [
            (
                "soa2026",
                166,
                "a full three- axis controlled spacecraft requires three wheels mounted orthogonally",
            ),
            ("soa2026", 166, "a four-wheel configuration is often used to provide fault tolerance"),
        ],
        ["three wheel|three reaction wheel|3 wheel", "four wheel|four reaction wheel|4 wheel"],
        "Three orthogonal wheels; a four-wheel configuration provides fault tolerance where SWaP forbids redundant wheels.",
    ),
    (
        "soa-07",
        "numeric",
        "How accurately can modern star trackers determine the boresight direction?",
        [
            (
                "soa2026",
                171,
                "Most modern star trackers can provide knowledge of the sensor's boresight to within a few arcseconds",
            )
        ],
        ["arcsecond|arc second"],
        "Within a few arcseconds.",
    ),
    (
        "soa-08",
        "factual",
        "When did the current solar maximum start and how long is it expected to persist?",
        [("soa2026", 195, "the solar maximum that started in 2024")],
        ["2024", "2026"],
        "It started in 2024 and is expected to persist through 2026.",
    ),
    (
        "soa-09",
        "numeric",
        "What is the average historical cost of adding radiation shielding relative to the total spacecraft cost?",
        [
            (
                "soa2026",
                216,
                "the average historical cost for adding shielding to a mission is below 10% of the total cost of the spacecraft",
            )
        ],
        ["10"],
        "Below 10 % of the total spacecraft cost.",
    ),
    (
        "soa-10",
        "factual",
        "How does a traditional heat pipe return condensed liquid to the hot end?",
        [
            (
                "soa2026",
                238,
                "The wick transports the condensed liquid back to the hot end via capillary action",
            )
        ],
        ["capillary"],
        "A porous wick returns the liquid by capillary action.",
    ),
    (
        "soa-11",
        "table_lookup",
        "Which real-time operating system listed for small spacecraft is released under the Apache 2.0 license?",
        [
            (
                "soa2026",
                270,
                "Zephyr OS Real-time OS for embedded systems. Yes C Yes, Apache 2.0 License",
            )
        ],
        ["Zephyr"],
        "Zephyr OS.",
    ),
    (
        "soa-12",
        "numeric",
        "What does SpaceX's Transporter rideshare program charge for a small payload?",
        [
            (
                "soa2026",
                322,
                "SpaceX's Transporter rideshare program offers Falcon 9 rides starting at $350k for ~50 kg",
            )
        ],
        ["350 k|350000", "50 kg"],
        "Rides start at $350k for about 50 kg.",
    ),
    (
        "soa-13",
        "numeric",
        "What ballistic coefficient does the report give for a 6U spacecraft with 0.06 m2 area and 6 kg mass?",
        [
            (
                "soa2026",
                432,
                "a 6U spacecraft with an area of 0.06 m2 and an assumed mass of 6 kg has a ballistic coefficient of 45",
            )
        ],
        ["45"],
        "A ballistic coefficient of 45.",
    ),
    (
        "soa-14",
        "numeric",
        "Under the FCC's 2018 proposed small satellite process, what maximum in-orbit lifetime and deployment altitude apply?",
        [
            (
                "soa2026",
                283,
                "The maximum in-orbit lifetime of each individual satellite will be six years, including de-orbiting time, and they would have to be deployed under 600 km altitude",
            )
        ],
        ["six year|6 year", "600 km"],
        "Six years including de-orbiting, deployed below 600 km.",
    ),
    (
        "soa-15",
        "factual",
        "Why does the Nanoracks CubeSat Deployer have smooth inside walls?",
        [
            (
                "soa2026",
                334,
                "The inside walls of the NRCSD are a smooth-bore design to minimize and/or preclude hang-up or jamming of CubeSat appendages",
            )
        ],
        ["hang-up|hang up|jamming"],
        "To minimise hang-up or jamming of CubeSat appendages during deployment.",
    ),
    (
        "soa-16",
        "factual",
        "What is the most accessible attack path for a remote adversary against a space system?",
        [
            (
                "soa2026",
                387,
                "The most accessible path for a remote adversary is typically the end-to-end command path",
            )
        ],
        ["command path"],
        "The end-to-end command path.",
    ),
    (
        "soa-17",
        "definition",
        "When is a small spacecraft avionics architecture called centralized?",
        [("soa2026", 252, "If the primary OBC is responsible for all commanding")],
        ["single|all commanding|all the commanding"],
        "When the primary OBC performs all the meaningful functions, i.e. commanding, data handling, timekeeping and fault detection.",
    ),
    (
        "soa-18",
        "factual",
        "How massive is the UniSat-7 microsatellite and what propellant does its T4i REGULUS module use?",
        [("soa2026", 121, "The UniSat-7 mission, led by GAUSS, is a 36-kg microsatellite")],
        ["36 kg", "iodine"],
        "UniSat-7 is a 36-kg microsatellite; REGULUS uses iodine propellant.",
    ),
    (
        "soa-19",
        "factual",
        "How is heat transferred in a vacuum?",
        [
            (
                "soa2026",
                230,
                "In a vacuum, heat is transferred only by radiation and conduction with no convection",
            )
        ],
        ["radiation", "conduction"],
        "Only by radiation and conduction; there is no convection.",
    ),
    (
        "soa-20",
        "factual",
        "What kind of electrical resistance heater is most often used on small spacecraft?",
        [
            (
                "soa2026",
                241,
                "Electrical resistance heaters used on small spacecraft are most often Kapton heaters",
            )
        ],
        ["Kapton"],
        "Kapton (polyimide film) heaters.",
    ),
    (
        "soa-21",
        "numeric",
        "To what temperature are cryocoolers designed to cool?",
        [
            (
                "soa2026",
                242,
                "Cryocoolers are refrigeration devices designed to cool to temperatures of approximately 100K and below",
            )
        ],
        ["100 K"],
        "Approximately 100 K and below.",
    ),
    (
        "soa-22",
        "numeric",
        "What share of reported small satellite failures have mechanisms contributed to?",
        [
            (
                "soa2026",
                205,
                "Mechanisms have contributed to over 10% of reported small satellite failures",
            )
        ],
        ["10"],
        "Over 10 %.",
    ),
    (
        "soa-23",
        "factual",
        "Which legacy L-band networks can CubeSats use through network-specific transponders?",
        [
            (
                "soa2026",
                280,
                "In L-band, CubeSats can take advantage of legacy communications networks such as Globalstar and Iridium",
            )
        ],
        ["Globalstar", "Iridium"],
        "Globalstar and Iridium.",
    ),
    (
        "soa-24",
        "factual",
        "Why can the same propulsion device be assessed at different technology readiness levels?",
        [
            (
                "soa2026",
                82,
                "The same device may be assessed as being at different TRLs for infusion into different missions",
            )
        ],
        ["different TRL"],
        "TRL depends on the end-user application: the same device may rate differently for different missions and environments.",
    ),
]

# --- documents added in the second round -------------------------------------------------------

LSP = [
    (
        "l-01",
        "numeric",
        "What is the largest CubeSat form factor that LSP-REQ-317.01 Revision B permits?",
        [
            (
                "lspreq317",
                8,
                "no larger than a 6U (30x20x10cm) form factor",
                [("lspreq317", 2, "increase CubeSat upper size limit to 6U")],
            )
        ],
        ["6U"],
        "No larger than 6U, about 30 x 20 x 10 cm (LSP-REQ-317.01 6.2.3).",
    ),
    (
        "l-02",
        "numeric",
        "For how long after on-orbit deployment must a CubeSat not radiate RF under LSP-REQ-317.01?",
        [
            (
                "lspreq317",
                9,
                "CubeSats shall not radiate RF from the time of delivery to LV through 45 minutes after on-orbit deployment",
            )
        ],
        ["45 minutes"],
        "From delivery to the launch vehicle until 45 minutes after deployment (6.2.10).",
    ),
    (
        "l-03",
        "numeric",
        "What frequency and current limits apply to a CubeSat's real time clock circuit under LSP-REQ-317.01?",
        [
            ("lspreq317", 9, "Real time clock frequencies shall be less than 320 kHz"),
            (
                "lspreq317",
                9,
                "Real time clock circuits shall be current limited to less than 10 mA",
            ),
        ],
        ["320 kHz", "10 mA"],
        "Below 320 kHz and current-limited to below 10 mA (6.2.9.2 and 6.2.9.3).",
    ),
    (
        "l-04",
        "table_lookup",
        "What random vibration level must a CubeSat and dispenser pass in qualification testing under LSP-REQ-317.01?",
        [("lspreq317", 11, "MPE + 6 dB for (3) minutes")],
        ["6 dB", "3 minutes|three minutes"],
        "MPE + 6 dB for 3 minutes in each of 3 axes (Table 1).",
    ),
    (
        "l-05",
        "table_lookup",
        "How many thermal vacuum cycles does LSP-REQ-317.01 require for dispenser qualification, protoflight and acceptance testing?",
        [("lspreq317", 11, "Thermal Vacuum Cycle (Dispenser Only)")],
        ["8", "4", "2"],
        "8 cycles for qualification, 4 for protoflight and 2 for acceptance (Table 1).",
    ),
    (
        "l-06",
        "numeric",
        "What factors of safety apply to a dispenser qualified by strength analysis only in LSP-REQ-317.01?",
        [("lspreq317", 12, "1.6 X Limit load with respect to material yield strength")],
        ["1.6", "2.0|2 x|2x"],
        "1.6 x limit load against yield and 2.0 x limit load against ultimate strength (Table 2).",
    ),
    (
        "l-07",
        "factual",
        "Who provides the Certification of Flight Readiness for dispenser systems that fly on NASA expendable launch vehicle missions?",
        [
            (
                "lspreq317",
                4,
                "It is the responsibility of the LSP to provide Certification of Flight Readiness (CoFR) statements",
            )
        ],
        ["Launch Services Program|LSP"],
        "The NASA Launch Services Program (LSP) (LSP-REQ-317.01 1.1).",
    ),
    (
        "l-08",
        "definition",
        "How does LSP-REQ-317.01 define the maximum predicted environment for dynamic environments?",
        [
            (
                "lspreq317",
                6,
                "Envelopes a P95/50 or mean + 5 dB of flight environments",
                [
                    (
                        "lspreq317",
                        11,
                        "random MPE envelopes a P95/50 or mean + 5 dB of flight environments",
                    )
                ],
            )
        ],
        ["P95/50|95/50", "5 dB"],
        "It envelopes the P95/50 level, or the mean plus 5 dB, of the flight environments.",
    ),
]

PROP = [
    (
        "p-01",
        "factual",
        "When is the CSLI Announcement of Partnership Opportunity released each year, and where is it posted?",
        [
            (
                "proposers",
                4,
                "The announcement is released each August and is posted on https://sam.gov",
                [
                    (
                        "cubesat101",
                        11,
                        "Each year—typically in early August—the CSLI solicits proposals",
                    ),
                    ("cubesat101", 25, "the AoPO is posted in early August"),
                ],
            )
        ],
        ["August", "sam.gov"],
        "Each August, on sam.gov (Proposer's Guide 2.1).",
    ),
    (
        "p-02",
        "factual",
        "Where must organizations send their proposal in response to the AoPO?",
        [("proposers", 5, "e-mail their proposal to hq-launchservices@mail.nasa.gov")],
        ["hq-launchservices@mail.nasa.gov"],
        "By e-mail to hq-launchservices@mail.nasa.gov (Proposer's Guide 2.2).",
    ),
    (
        "p-03",
        "numeric",
        "When is the Final Report due for CSLI missions external to NASA?",
        [("proposers", 5, "Final Report, which is due 9 months after launch or deployment")],
        ["9 months|nine months"],
        "9 months after launch or deployment (Proposer's Guide 2.3).",
    ),
    (
        "p-04",
        "factual",
        "Which two parts of a CSLI proposal have historically lost respondents the most points?",
        [
            (
                "proposers",
                6,
                "The merit and feasibility reviews have been the two areas that respondents seem to lose the most points",
            )
        ],
        ["merit", "feasibility"],
        "The merit review and the feasibility review (Proposer's Guide 3.1).",
    ),
    (
        "p-05",
        "factual",
        "Should a CSLI proposal include a Preliminary Design Review or Critical Design Review?",
        [
            (
                "proposers",
                6,
                "a Preliminary Design Review and/or Critical Design Review is not a requirement",
            )
        ],
        [
            "not a requirement|not required|upon request|unless requested|unless specifically requested"
        ],
        "No; they are not a requirement and should only be available on request (Proposer's Guide 3.0).",
    ),
    (
        "p-06",
        "definition",
        "What should the feasibility review assess, according to the Proposer's Guide?",
        [
            (
                "proposers",
                8,
                "The feasibility review should assess the technical implementation, including feasibility, resiliency, risk, and the probability of success",
            )
        ],
        ["resiliency", "probability of success"],
        "Technical implementation: feasibility, resiliency, risk and probability of success (3.1.2).",
    ),
]

LESSONS = [
    (
        "le-01",
        "factual",
        "What should a CubeSat of 3U or larger planning an altitude of 540 km or higher consider, according to the CSLI lessons learned?",
        [
            (
                "lessons",
                4,
                "540 km or higher ensure that you have considered how you will passivate your batteries and reaction wheels",
            )
        ],
        ["passivate|passivation|passivating", "reaction wheel"],
        "How it will passivate its batteries and reaction wheels.",
    ),
    (
        "le-02",
        "factual",
        "Why might a CubeSat with a drag device for de-orbit fail to get approved, according to the lessons learned?",
        [
            (
                "lessons",
                3,
                "will face greater scrutiny from the regulatory community and may not be approved",
            )
        ],
        ["scrutiny"],
        "Drag-device CubeSats face greater regulatory scrutiny and may not be approved.",
    ),
    (
        "le-03",
        "procedure",
        "What does the CSLI lessons-learned list advise for the communications design of a CubeSat?",
        [("lessons", 5, "add a redundant downlink if possible")],
        ["redundant downlink", "single ground station|multiple ground stations"],
        "A robust two-way design with a redundant downlink, and not relying on one ground station.",
    ),
    (
        "le-04",
        "factual",
        "Which amateur radio communities does the lessons-learned document point CubeSat teams to?",
        [("lessons", 5, "SatNOGS community")],
        ["SatNOGS", "AMSAT", "ARRL|American Radio Relay League"],
        "SatNOGS, AMSAT and the ARRL.",
    ),
    (
        "le-05",
        "numeric",
        "How far out should smaller milestones be defined when building a CubeSat project schedule, according to the lessons learned?",
        [("lessons", 3, "define smaller, achievable milestones up to two-weeks out")],
        ["two weeks|2 weeks|two-weeks"],
        "Up to two weeks out.",
    ),
]

JSPOC = [
    (
        "j-01",
        "numeric",
        "Through which form, and how many days before launch, should launch information be given to the JSpOC?",
        [("jspoc", 3, "preferably through the R-15 Form, 10-30 days prior to launch")],
        ["R-15", "10", "30"],
        "The R-15 form, 10 to 30 days before launch.",
    ),
    (
        "j-02",
        "numeric",
        "How far apart should CubeSats be deployed during non-powered flight, according to the JSpOC recommendations?",
        [("jspoc", 3, "no closer than 60 seconds apart")],
        ["60 seconds"],
        "No closer than 60 seconds apart.",
    ),
    (
        "j-03",
        "factual",
        "Does the JSpOC command or communicate with CubeSats?",
        [("jspoc", 1, "The JSpOC does not command and control satellites")],
        ["does not|do not|doesn't|cannot"],
        "No; it does not command, communicate with or provide telemetry of satellites.",
    ),
    (
        "j-04",
        "factual",
        "What happens if the JSpOC cannot identify a newly deployed CubeSat?",
        [
            (
                "jspoc",
                1,
                "categorize the objects as unknown analyst satellites",
                [
                    (
                        "jspoc",
                        3,
                        "the JSpOC may be forced to catalog the objects as analyst satellites",
                    )
                ],
            )
        ],
        ["analyst satellite"],
        "It may catalog the objects as unknown analyst satellites, which are not publicly releasable.",
    ),
    (
        "j-05",
        "numeric",
        "How long should CubeSat identification markers keep working, according to the JSpOC recommendations?",
        [("jspoc", 2, "Markers should function for at least two months")],
        ["two months|2 months"],
        "At least two months.",
    ),
]

GSFC = [
    (
        "g-01",
        "table_lookup",
        "What minimum system-level testing time does the Mission Success Handbook give for a CubeSat with an expected lifetime of one to five years?",
        [("gsfc8007", 12, "Min. 500-hrs system-level testing time")],
        ["500"],
        "At least 500 hours of system-level testing (Table 2).",
    ),
    (
        "g-02",
        "numeric",
        "How many hours of failure-free performance testing does the Mission Success Handbook recommend at the hot and cold extremes?",
        [
            (
                "gsfc8007",
                23,
                "Failure-free performance duration of 100 hours hot and 100 hours cold",
            )
        ],
        ["100"],
        "100 hours hot and 100 hours cold.",
    ),
    (
        "g-03",
        "factual",
        "Is acoustic testing generally needed for CubeSats according to the Mission Success Handbook?",
        [
            (
                "gsfc8007",
                19,
                "Random vibration, without acoustics testing, is generally sufficient for cubesats",
            )
        ],
        ["random vibration", "surface area"],
        "No; random vibration alone is generally sufficient because CubeSats lack large surface areas.",
    ),
    (
        "g-04",
        "definition",
        'What does the "Do No Harm" risk classification mean in the Mission Success Handbook?',
        [
            (
                "gsfc8007",
                11,
                "There are no requirements to last any amount of time, only not to harm the host platform",
            )
        ],
        ["host", "very high"],
        "Acceptable technical risk is very high; the mission need only avoid harming the host platform.",
    ),
    (
        "g-05",
        "numeric",
        "How should the protoflight vibration environment for a CubeSat be derived according to the Mission Success Handbook?",
        [
            (
                "gsfc8007",
                19,
                "derived as the envelope of limit level + 3dB and minimum workmanship",
            )
        ],
        ["3 dB", "workmanship"],
        "As the envelope of limit level + 3 dB and the minimum workmanship level.",
    ),
    (
        "g-06",
        "factual",
        "How likely does the Mission Success Handbook say it is that a CubeSat will last a year or more?",
        [
            (
                "gsfc8007",
                9,
                "the expectation that any cubesat will have a \u201chigh\u201d likelihood of lasting a significant amount of time (one year or greater) should be very low",
            )
        ],
        ["very low"],
        "The expectation of a high likelihood of lasting a year or more should be very low.",
    ),
]

CROSS = [
    (
        "x-01",
        "multi_hop",
        "How long must deployables wait before deploying according to the CDS, and which CubeSat 101 test verifies that timing?",
        [
            (
                "cds",
                15,
                "shall wait to deploy a minimum of 30 minutes after the CubeSat's deployment switch(es) are activated during dispenser ejection",
            ),
            (
                "cubesat101",
                68,
                "The DITL report will show that the CubeSat's timers and inhibit design function correctly",
            ),
        ],
        ["30 minutes", "DITL|day in the life"],
        "30 minutes (CDS 2.4.4); the Day In The Life test shows timers and inhibits function correctly (CubeSat 101 6.9.1).",
    ),
    (
        "x-02",
        "multi_hop",
        "What outgassing limits does the CDS set and which test described in CubeSat 101 verifies outgassing?",
        [
            (
                "cds",
                10,
                "CubeSats materials shall have a Total Mass Loss (TML) of less than or equal to 1.0 %",
            ),
            (
                "cubesat101",
                70,
                "This bakeout is required on almost all missions, primarily to allow the CubeSat's materials to outgas",
            ),
        ],
        ["1.0", "0.1", "bakeout|thermal vacuum|TVAC"],
        "TML at most 1.0 % and CVCM at most 0.1 %; checked by the thermal vacuum bakeout.",
    ),
    (
        "x-03",
        "multi_hop",
        "What is required if a CubeSat uses battery cells that are not UL listed?",
        [
            (
                "cds",
                14,
                "Additional manufacturer documentation and/or testing will be required for modified, customized, or non-UL-listed cells",
            ),
            (
                "cubesat101",
                24,
                "If you use a battery without the UL certification or try to make your own battery, the launch provider will require you to perform extra testing",
            ),
        ],
        ["testing"],
        "Additional documentation and testing: the launch provider will require extra tests to prove robustness.",
    ),
    (
        "x-04",
        "multi_hop",
        "What orbital lifetime limit applies to U.S. spacecraft, and who prepares the debris assessment for CSLI CubeSats?",
        [
            (
                "soa2026",
                430,
                "a maximum 25-year post-mission orbital lifetime",
                [
                    (
                        "soa2026",
                        428,
                        "within a maximum of 25 years after the completion of their mission",
                    )
                ],
            ),
            (
                "cubesat101",
                41,
                "NASA will be responsible for ensuring that all CSLI CubeSats comply with NASA orbital debris mitigation requirements and will generate the Orbital Debris Assessment Report",
                [
                    ("cubesat101", 43, "will generate the Orbital Debris Assessment Report"),
                    ("cubesat101", 44, "will generate the Orbital Debris Assessment Report"),
                    ("cubesat101", 45, "will generate the Orbital Debris Assessment Report"),
                    ("cubesat101", 46, "will generate the Orbital Debris Assessment Report"),
                    ("cubesat101", 62, "ODAR document will be generated by NASA LSP"),
                ],
            ),
        ],
        ["25 year", "NASA"],
        "25 years after the mission; NASA generates the ODAR for CSLI CubeSats.",
    ),
    (
        "x-05",
        "multi_hop",
        "How is a 1U CubeSat defined, and what maximum mass does the CDS allow for it?",
        [
            (
                "cubesat101",
                12,
                "A 1U CubeSat is a 10 cm cube with a mass of approximately 1 to 1.33 kg",
            ),
            (
                "cds",
                12,
                "1U 2.00 1.5U 3.00 2U 4.00",
                [("cds", 7, "A 1U CubeSat is a 10 cm cube with a mass of up to 2 kg")],
            ),
        ],
        ["10 cm", "2 kg|2.00 kg"],
        "A 10 cm cube of about 1 to 1.33 kg; the CDS allows up to 2.00 kg.",
    ),
    (
        "x-06",
        "multi_hop",
        "Does a NOAA remote sensing license authorize radio transmissions, and which agency must see it first?",
        [
            (
                "soa2026",
                283,
                "A NOAA license is not an RF license and conveys no authority for the radiation of RF energy for communication",
            ),
            (
                "cubesat101",
                29,
                "the FCC will need to see your license from NOAA before it will finish processing your RF license",
            ),
        ],
        ["not an RF license|no authority|does not", "FCC"],
        "No, a NOAA license is not an RF license; the FCC needs to see it before finishing the RF license.",
    ),
    (
        "x-07",
        "multi_hop",
        "How many independent RF inhibits do the CubeSat Design Specification and LSP-REQ-317.01 each require?",
        [
            (
                "cds",
                14,
                "The CubeSat shall have at least three independent RF inhibits to prohibit inadvertent RF transmission",
            ),
            (
                "lspreq317",
                9,
                "at least 3 independent inhibits to prevent inadvertent RF transmission",
                [("lspreq317", 2, "Update 6.2.11 to 3 inhibits for RF Transmission")],
            ),
        ],
        ["three|3"],
        "Both require at least three independent inhibits against inadvertent RF transmission.",
    ),
    (
        "x-08",
        "multi_hop",
        "Do the CubeSat Design Specification and LSP-REQ-317.01 Revision B agree on the largest CubeSat size?",
        [
            (
                "cds",
                7,
                "This standard primary objective is to provide specifications for the design of CubeSats ranging from 1U to 12U",
            ),
            ("lspreq317", 8, "no larger than a 6U (30x20x10cm) form factor"),
        ],
        ["12U", "6U"],
        "No: the CDS covers 1U to 12U, while LSP-REQ-317.01 Rev B allows at most 6U.",
    ),
    (
        "x-09",
        "multi_hop",
        "Does the CubeSat Design Specification allow a CubeSat to carry propulsion, and what does LSP-REQ-317.01 say?",
        [
            (
                "cds",
                9,
                "Any propulsion systems shall be designed, integrated, and tested in accordance with AFSPCMAN 91-710 Volume 3",
            ),
            ("lspreq317", 8, "CubeSat shall not contain propulsion systems"),
        ],
        [
            "AFSPCMAN 91-710",
            "not contain propulsion|prohibit|forbid|not permitted|not allowed|not allow|no propulsion",
        ],
        "The CDS allows propulsion built and tested to AFSPCMAN 91-710; LSP-REQ-317.01 Rev B says CubeSats shall not contain propulsion.",
    ),
    (
        "x-10",
        "multi_hop",
        "Which document do both the Proposer's Guide and the lessons-learned document recommend that first-time developers read?",
        [
            (
                "proposers",
                3,
                "including, CubeSat 101: Basic Concepts and Processes for First-Time CubeSat Developers",
            ),
            (
                "lessons",
                1,
                "The CubeSat 101: Basic Concepts and Processes for First-Time CubeSat Developers document provides guidance",
            ),
        ],
        ["CubeSat 101"],
        "CubeSat 101: Basic Concepts and Processes for First-Time CubeSat Developers.",
    ),
    (
        "x-11",
        "multi_hop",
        "Which launch-service requirements document does the Mission Success Handbook name for LSP-hosted CubeSats, and what is the largest size that document allows?",
        [
            ("gsfc8007", 10, "LSP-Req-317.01 (for LSP hosted cubesats)"),
            ("lspreq317", 8, "no larger than a 6U (30x20x10cm) form factor"),
        ],
        ["LSP-REQ-317.01", "6U"],
        "LSP-REQ-317.01, which allows CubeSats up to 6U.",
    ),
    (
        "x-12",
        "multi_hop",
        "What minimum temperature does LSP-REQ-317.01 set for thermal vacuum bakeout, and why is bakeout performed according to CubeSat 101?",
        [
            ("lspreq317", 11, "Min. Temp 70"),
            (
                "cubesat101",
                70,
                "This bakeout is required on almost all missions, primarily to allow the CubeSat's materials to outgas",
            ),
        ],
        ["70", "outgas"],
        "At least 70 degrees C; bakeout lets materials outgas contaminants before launch.",
    ),
]

UNANSWERABLE = [
    (
        "u-01",
        "What payload mass can SpaceX Starship deliver to low Earth orbit?",
        ["Starship", "Super Heavy"],
    ),
    ("u-02", "What are the dimensions of Amazon's Project Kuiper satellites?", ["Kuiper"]),
    ("u-03", "Can a CubeSat use blockchain to secure its telemetry?", ["blockchain"]),
    (
        "u-04",
        "Does the CubeSat Design Specification require manufacturers to hold ISO 9001 certification?",
        ["ISO 9001"],
    ),
    ("u-05", "What is the schedule of the Mars Sample Return mission?", ["Mars Sample"]),
    (
        "u-06",
        "How well does nuclear thermal propulsion work on small spacecraft?",
        ["nuclear thermal"],
    ),
    ("u-07", "What is the signal structure of the GPS III constellation?", ["GPS III"]),
    ("u-08", "Which CMMC level is required for CubeSat ground software?", ["CMMC"]),
    ("u-09", "What is the capital of France?", ["capital of France"]),
    ("u-10", "Give me a recipe for sourdough bread.", ["sourdough"]),
    ("u-11", "What is Rocket Lab's current stock price?", ["stock price"]),
    ("u-12", "How would antimatter propulsion work on a small satellite?", ["antimatter"]),
    ("u-13", "Which quantum computer can be flown as an onboard processor?", ["quantum computer"]),
    (
        "u-14",
        "What does launch insurance for a CubeSat cost per year as an insurance premium?",
        ["insurance premium"],
    ),
    (
        "u-15",
        "What is the maximum page limit for a CSLI proposal?",
        ["page limit"],
    ),
    (
        "u-16",
        "What fee must a team pay to submit a proposal to the CSLI announcement?",
        ["submission fee", "proposal fee"],
    ),
    (
        "u-17",
        "What is the launch cost per kilogram for a CubeSat flown through CSLI?",
        ["cost per kilogram", "price per kilogram"],
    ),
    (
        "u-18",
        "What indemnification terms does the CRADA for CSLI selectees contain?",
        ["indemnif"],
    ),
    (
        "u-19",
        "Which Raspberry Pi model do the lessons learned recommend as a flight computer?",
        ["Raspberry Pi"],
    ),
    (
        "u-20",
        "What wind tunnel tests must a CubeSat pass before it is accepted for launch?",
        ["wind tunnel"],
    ),
]


def _gold(entry: tuple) -> dict:
    doc, page, quote, *rest = entry
    out: dict = {"doc": doc, "page": page, "quote": quote}
    if rest:
        out["alt"] = [{"doc": d, "page": p, "quote": q} for d, p, q in rest[0]]
    return out


def rows() -> list[dict]:
    out: list[dict] = []
    for group in (CDS, C101, SOA, LSP, PROP, LESSONS, JSPOC, GSFC, CROSS):
        for n, (qid, qtype, question, gold, facts, reference) in enumerate(group):
            out.append(
                {
                    "id": qid,
                    "split": "dev" if n % 2 == 0 else "test",
                    "type": qtype,
                    "question": question,
                    "answerable": True,
                    "gold": [_gold(g) for g in gold],
                    "key_facts": facts,
                    "reference": reference,
                }
            )
    for n, (qid, question, absent) in enumerate(UNANSWERABLE):
        out.append(
            {
                "id": qid,
                "split": "dev" if n % 2 == 0 else "test",
                "type": "unanswerable",
                "question": question,
                "answerable": False,
                "gold": [],
                "key_facts": [],
                "reference": "",
                "absent": absent,
            }
        )
    return out


if __name__ == "__main__":
    target = Path(__file__).resolve().parent.parent / "eval" / "golden.jsonl"
    data = rows()
    target.parent.mkdir(exist_ok=True)
    target.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in data) + "\n", encoding="utf-8"
    )
    dev = sum(r["split"] == "dev" for r in data)
    print(f"wrote {len(data)} questions ({dev} dev / {len(data) - dev} test) to {target}")
