# Milestone 2: links, explained

How `orbsched links` decides who can talk to whom, and what it leaves out.

## Ground contacts: elevation and the mask

A ground station sees a satellite when the satellite is above its horizon.
The angle above the horizon is the **elevation**: 90° is straight overhead,
0° is on the horizon. Real stations only use satellites above a minimum
elevation, the **mask**, because near the horizon the signal crosses much
more atmosphere and is easily blocked by terrain and buildings. Starlink's original
filings used 25°, which is the default here; amateur SatNOGS stations publish
their own, often 0 to 10°.

The code converts each satellite's position to the Earth-fixed frame (ITRS),
takes the vector from the station to the satellite, and measures its angle
from the station's horizon plane. The horizon is perpendicular to the local
vertical of the WGS84 ellipsoid, not to the line to Earth's centre.

A **pass** (contact window) is a run of time steps above the mask. For each
pass the code records the start and end, the duration, the peak elevation and
the **slant range**: the straight-line distance from station to satellite at
closest approach. Directly overhead at 550 km the slant range is 550 km; at a
25° mask it grows to about 1,120 km.

### How much sky does one station cover?

At altitude h and mask ε, a station sees a cap of the Earth with half-angle

    λ = arccos(R cos ε / (R + h)) − ε

which at 550 km and 25° is about 8.5°, or roughly 950 km on the ground. So:

- A pass straight overhead lasts about 2λ / 360° of an orbit: roughly 4.5
  minutes of a 96-minute orbit. Most passes are lower and shorter.
- A station can only see an orbit if it lies within λ of the ground track.
  A 53° shell reaches 53° + 8.5° ≈ 61.5° latitude, so Svalbard (78° N),
  Kiruna, Fairbanks and Troll never see it. That's a real effect, and the
  reason polar ground stations pair with polar orbits.

## Inter-satellite links

Starlink satellites carry three or four laser terminals and relay traffic
between each other. Here two satellites can link when:

1. **They are in range.** Default 5,000 km, about what optical terminals in
   service are quoted at.
2. **The line between them clears the atmosphere.** The straight segment must
   stay above a grazing altitude (default 80 km) over the Earth, treated as a
   sphere. For two satellites at the same radius r that means a central angle
   below 2 arccos((R + 80 km) / r), about 42° at 550 km.
3. **They are in the same shell and fly the same way.** A shell is a group of
   satellites with nearly the same inclination (within 1°) and orbit radius
   (within 20 km). Partners must also head within 30° of each other, which
   rules out the opposite side of a crossing plane, where two satellites pass
   each other at about 15 km/s and a laser could never hold lock.
4. **They are the nearest in one of four directions.** Each satellite looks
   for its nearest partner ahead, behind, to the right and to the left of its
   direction of travel. That gives the "+grid" real meshes use: two links
   along the orbit plane and two across to the neighbouring planes.
5. **They choose each other.** A pair is linked only when both ends picked
   it, so no satellite ever needs more than four terminals.

A k-d tree per shell finds the nearest candidates, so a 10,000-satellite
snapshot takes a fraction of a second instead of checking 50 million pairs.

Why per shell: real Starlink is several shells at different inclinations
(43°, 53°, 70°, 97.6°) and altitudes, plus satellites still raising or
lowering their orbits. An earlier version simply linked each satellite to its
four nearest mutual neighbours. On the real catalogue that paired satellites
across shells, whose relative motion is fast and whose choices rarely agree,
and only about 78-92% of satellites had a route to the ground. Keeping links
inside a shell fixes that: on a synthetic mix of the main shells every
shell's satellites reach the ground. Satellites between shells (orbit
raising, decaying) find no partner and stay off the mesh, which is also what
happens in reality until they reach their slot.

### Operational satellites

A whole-fleet "share with a route" mixes two populations. On the CelesTrak
catalogue of 20 December 2026 (11,140 satellites), about 1,950 are not in a
working shell: early v1.0 satellites being lowered to burn up (they carry no
laser terminals at all) and fresh launches below 400 km still raising their
orbits. Most of them have no route, so only 85-88% of the whole fleet does.

`operational_mask` sets these aside using each element set's mean altitude
and inclination: a satellite is operational when at least 100 satellites
share its orbit (within 1° of inclination and 5 km of mean altitude) and its
mean altitude is at least 400 km. The time series then reports
`operational_routed_frac` next to the whole-fleet figure. On the same
catalogue that is 9,189 operational satellites, of which 99.7-100% have a
route to the ground over six hours.

This is a reporting heuristic, and it has limits:

- One element set can't tell a satellite parked in a shell from one passing
  through it. A robust version would compare two downloads days apart and
  flag satellites whose altitude changed.
- The 400 km floor is Starlink-specific. If SpaceX fills a new shell below
  it, those satellites would be set aside, and their poor connectivity (a
  half-filled shell can't form a grid) would be hidden rather than reported.
  An attempt to use orbit-plane spread instead failed: Earth's bulge (J2)
  turns low orbit planes fast enough that a few weeks of launches already
  cover all 360° of RAAN.

## The network over time

Every `--graph-step` seconds (default 10 minutes) the code builds a graph:
satellites and stations are nodes, laser links and ground contacts are
edges, weighted by distance. A shortest-path search from all stations at once
gives each satellite:

- **hops to the ground**: links on the shortest route, counting the final
  ground link (1 means a station is in direct view);
- **path length and latency**: the route's length divided by the speed of
  light. This is pure propagation delay, with no switching or queuing.

For Starlink-like shell 1 with ten stations over a day, under 5% of
satellites see a station at any moment, but every one of them can reach one
through the laser mesh, with a median one-way light time of about 17 ms
(95th percentile about 32 ms).

## What this leaves out

Worth knowing before an expert asks:

- **No link budget.** A link is on or off by geometry. Real links have data
  rates that fall with range and elevation, and rain fade on Ka/Ku band.
- **No pointing, slewing or acquisition.** Laser terminals take time to
  re-point and lock on, so real constellations keep mostly fixed partners.
  Here partners are re-chosen at each snapshot by the same grid rule, which
  gives mostly the same partners but can switch one instantly, which is
  optimistic.
- **The topology is this model's, not Starlink's.** SpaceX doesn't publish
  which satellites link to which, how cross-plane links behave near the
  turning latitudes, or whether shells link to each other. The grid is the
  standard assumption in the research literature, not a reconstruction.
- **Latency is light time only.** One-way propagation along the route, with
  no switching, queuing or processing, and no ground-to-internet leg. Real
  user latency is higher.
- **No capacity.** A route exists or doesn't; nothing yet limits how much
  data it carries. That arrives with the scheduler (milestone 4).
- **Stand-in ground stations.** The built-in sites are Earth-observation
  and science stations and SatNOGS sites are amateur receivers; neither talks
  to Starlink. They give realistic geography for coverage studies.
- **Sphere for line of sight.** The grazing check uses the equatorial radius,
  slightly optimistic over the poles where the Earth is 21 km flatter.
