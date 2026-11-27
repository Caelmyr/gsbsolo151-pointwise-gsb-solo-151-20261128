# CameLedger

CameLedger is a local photography workbench for stained and leaded glass. It examines original pane transmission, opaque came, light interruptions, reflected solder cues and possible haze. Findings retain original frames, detector support and the measurement inputs.

## Run locally

Run `docker compose up --build -d` and open [CameLedger on port 8197](http://127.0.0.1:8197/). Photos and reports are held in a local data volume. Set `CAMELEDGER_PORT` to change the host port. `docker compose stop` leaves the volume in place.

For standalone use, install the locked Python 3.11 dependencies and start `python -m cameledger.web` with `CAMELEDGER_DATA` set to a writable directory. The service listens on port 8080 and provides `/health`.

## Inspect a panel

- Open **Panel CL-22** for four explicitly synthetic camera views. The panel has contrasting colored panes, measured opaque divisions, small interruptions, reflected joint spots and a known source coverage gap.
- Select a transmitted-light capture to mark a pane or draw a came transect. For a joint or haze comparison, select a paired reflected-light photo on the same original grid.
- Save and review a finding, reproduce it from its original source photos, or exchange an archive that can be verified and restored.

The camera input is a single 8-bit PNG, TIFF, JPEG or WebP file up to 18 MiB. Each frame is at most 1024 pixels on either side and 750,000 pixels in total. Optional same-size detector masks identify measured pixels. Dark shapes and reflected points are optical observations. They are insufficient to determine metal composition or structural safety. [National Park Service guidance on stained glass documentation](https://home.nps.gov/articles/000/stained-glass.htm)
