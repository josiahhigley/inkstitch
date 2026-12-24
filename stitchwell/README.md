# Stitchwell

A Mac app for people with an embroidery machine: drop in a picture, a purchased design or type a name, check it, send it to
the machine. It uses the stitch engine of Ink/Stitch (`lib`), but needs neither Inkscape nor wxPython.
The machine it is made for is the Brother PE900 (one needle, 130 × 180 mm, PES files).

## Installing

Paste this line into Terminal on the Mac. It also updates the app, and the projects stay as they are:

```
curl -fsSL https://raw.githubusercontent.com/josiahhigley/inkstitch/main/stitchwell/mac/install.sh | bash
```

As long as this part of the program isn't merged, write `claude/level-up` instead of `main`.

If Terminal says "Possible malware, Paste blocked", click Paste Anyway. macOS 26.4 and newer can say this to people who rarely use Terminal.

## Parts

| file | does |
| --- | --- |
| `model.py` | the project: plain JSON, used by the page, the engine and saved files |
| `digitize/` | picture → `Artwork` (shapes which can be stitched, see `artwork.py`) |
| `designs.py` | embroidery files |
| `lettering.py`, `fonts.py`, `glyphs.py` | names and monograms, the fonts which are offered, reading the font files |
| `hand_stitches.py` | fonts of single lines as thick lines which look like stitched by hand |
| `fabrics.py` | settings for each fabric |
| `engine.py` | project → stitches in the order with the fewest thread changes |
| `machine.py` | thread colors, limits and files of the machine |
| `checks.py` | the quick review: problems in plain words, with fixes; the stabilizer and the place on the machine |
| `thread_words.py` | plain words for the thread colors, because the machine has only 61 names and some of them mean another color |
| `layers.py` | what lies on top of what, so fewer thread changes are needed |
| `tag_room.py` | where on the fabric of a tag something has room, beside the motif, the name and the lines which are there already |
| `applique.py` | designs which are made in steps: what has to be done with the fabric when the machine stops, and when it is too late to stitch on it |
| `render.py` | realistic pictures of stitches |
| `progress.py` | what slow code tells the user meanwhile |
| `service.py` | everything above as functions which return JSON |
| `server.py` | HTTP on 127.0.0.1 |
| `library.py` | saved projects, uploaded files, USB sticks, export |
| `uploads.py`, `sheet.py` | checking uploaded pictures, designs and zip files; the page to print |
| `units.py`, `miniature.py` | lengths in inches or mm; small pictures of a picture in every style |
| `app.py` | the Mac window |
| `web/` | the page: plain HTML, CSS and JavaScript modules, no build step, nothing is loaded from the internet |

## Words in the app

Write for someone who sews, not for someone who draws vectors. "Thread changes", not "color blocks". Say what to do, not
only what is wrong. Never show an error code, a file path with an id, or a word of Python.

## HTTP

All requests are for `http://127.0.0.1:<port>/`. The page is served from `/`. Every `/api` request needs the header
`X-Token` (or `?token=` for images) with the token in `<meta name="token">` of the page. Errors have a 4xx/5xx status and
`{"error": "sentence for the user"}`.  Requests with another `Host` or `Origin` are refused, so other web pages can't use the app.
Programs on the same computer can: they are able to read the token from the page.

`GET /api/app` →

```
{"name": "Stitchwell", "version": "0.1.0", "platform": "darwin",
 "hoops": [{"id", "name", "width", "height"}],
 "fabrics": [{"id", "name", "stabilizer", "topping", "needle", "hooping", "min_letter_height", "color", ...}],
 "threads": [{"name", "number", "color"}],            the 61 Brother colors
 "picture_extensions": ["jpg", ...], "design_extensions": ["pes", ...],
 "min_size": 1, "max_size": 400,                      mm, for the width of an item or the height of its letters
 "settings": {...}}                                   free-form JSON the page keeps, PUT /api/settings to save
```

`POST /api/files` (multipart, one or more `file`) → `{"files": [File], "errors": [{"name", "error"}]}`. Zip files are unpacked.

```
File: {"id": "3f2a….jpg", "name": "Rex", "type": "picture" | "design",
       "width", "height": pixels of a picture or mm of a design, "colors": [...] (designs), "stitches" (designs),
       "note": "" | "This file has no colors, so …",          something the user should know, also about the choice from a zip file
       "kind": "photo" | "drawing" | "flat" | "",             what the converter takes a picture for, "" for designs
       "content": [left, top, right, bottom]}                 0...1: a picture without its empty margin
```

`GET /api/files/<id>` → File, for items of saved projects.

`GET /api/files/<id>/thumbnail` → PNG (at most 512 px; stitches are drawn realistically).
`GET /api/files/<id>/picture` → the original as something a browser can show (also for HEIC), upright and at most 2400 px. The converter
reads the same file, so its pixels are the ones of the original as long as nothing has to be made smaller.
SVG files stay SVG for both, without scripts.

`POST /api/stitch` with a project (`model.Project`) → `service.Service.preview`:

```
{"blocks": [{"color": "#rrggbb", "machine_name": "Moss Green", "machine_color": "#…", "stop": false, "trims": 2, "stitches": 337,
             "minutes": 1.2, "thread_length": meters,
             "looks": "brown" | "",                            if the name of the machine means another color ("Amber Red")
             "shade": "the lighter one of two" | "",           if another thread has the same words ("looks", or the name without it)
             "number": "800" | "",                             on the spool from Brother, only if it has this color
             "hint": "Lay the fabric over this line" | "",      what to do when the machine stops after it, for appliques
             "runs": [{"item": "<item id>", "points": [x, y, x, y, ...]}]}],     mm, center of the hoop = 0, y points down
 "stats": {"stitches", "width", "height", "thread_changes", "trims", "bounds": [left, top, right, bottom],
           "minutes": all together, "stitching_minutes", "changing_minutes", "longest_minutes": of one thread,
           "thread_length", "bobbin_length": meters, "bobbins": 0.4 of a full one,
           "stiffness": "soft" | "medium" | "stiff",            how the embroidery will feel on this fabric
           "stabilizer": "Tear-away, medium, two layers",       for this fabric and so many stitches
           "topping": "Water-soluble film" | "",                only if this design needs it on this fabric
           "offset": [right, down] | null},                     mm to move it with the arrows of the machine, which starts in the
                                                                middle; [0, 0] if it is there, null if there is no room for it
 "checks": [{"id", "level": "error" | "warning" | "tip", "title", "detail", "item": id | null,
             "fix": null | {"label", "changes": [{"item": id | null, "key": "width" | "settings.height", "value"}]}}],
 "verdict": null | {"grade", "advice", "slow": bool},          for a project with only one picture: the grade of the converter together with
                                                               what the stitches tell, and only the most important advice
 "items": {"<item id>": {"width", "height", "natural_width", "natural_height", "colors": [original colors in stitching order],
                         "threads": {original color: "#rrggbb"},              what each of them is stitched with, without the ones which are left out
                         "called": "the upper “Tag”",                         in front of a note which isn't for everything in a block, with its place
                                                                              in the hoop if something else has the same name
                         "called_together": "“Tag”",                          the same for all copies together
                         "notes": [...], "errors": [...], "grade": "good" | "fair" | "poor" | "", "advice", "background_removed",
                         "part": [left, top, right, bottom] of the picture which the design covers, 0...1 (a border can reach out of it) | null,
                         "steps": [{"step": 0, "color": original color}],     the steps of an applique which are stitched, [] for others
                         "on_applique": null | {"applique": "<item id>", "before_step": 3 | null, "chosen": bool, "first_step": 2,
                                                "back_step": 3 | null, "is_unclear": bool, "over_edge": bool}}}}
```

A name means another color if the plain words for the thread and for the machine's color are of different kinds, for example brown and red
(`thread_words.py`). `fix` is null for the checks "covered" (one thing lies on top of another one) and "touching" (tags without a gap): only
the page knows where there is room, so it adds the button "Find a free place" itself, also for a picture or design which can't get small enough
for its tag ("over-edge"). On film it doesn't do this for what belongs on a tag, because there is no fabric beside it. Then "covered" has a `fix`
with a free place on the tag, if there is one. "covered" compares whole shapes: a sketch counts with everything between its lines, but not a wreath with
something in it, whichever was added first, and a name on a picture is meant like that. What only lies close to the lines of its tag isn't covered.

`tag_room.py` finds the places for all buttons which change something on a tag ("Make it fit", "Make it 9 mm", "Use 90%", "Find a free place").
The smallest change is the best one: the closest free place in full size, and a smaller size only if there is none. Free is what isn't needed by
other things on the same piece of fabric. The lines of the tag are avoided, too, unless something would have to get much smaller for that. What
belongs together stays together, in whichever order it was added: the smaller one of two things goes along if most of it lies on the larger one or
inside of it, like a name in a wreath. It never leaves the larger one by itself, so if that has to move, the button of the name moves both. What
gets larger stays near its old place. If there is no room, there is no button, and the text says so. Copies of a tag with the same things on it get
the same places, and these are only looked for once, because that takes a while. "Move everything into the hoop" keeps things on their tag, also
hidden ones, and tags which touched get a gap or stay together as they are.

The colors of the thread and the fabric decide about "hard-to-see", so the page also asks again when only `fabric_color` has changed. Until the answer is there the old checks are pale and can't be used.
What is the same for several copies of a thing is one check with the first of them as its `item`, and its fix changes all of them.
It has none if they would grow into each other, or have no room on their tag.

The machine stops between the steps of an applique, so each of them has its own block: the first entry of `steps` belongs to the first block with
stitches of this item. Tags and other things which are made in the hoop often get a back: when the front is finished, a piece of fabric is taped
under the hoop, and the next step holds it. What lies on such a design has to be stitched before that. `on_applique` tells before which step it
is stitched (null: after the last one), and whether somebody has chosen this with `before_step` of the item (more than the last step: at the
end). Before `first_step` there is no fabric which is held, and `back_step` would hold a back. If it isn't clear whether there is one, the item
comes last, and the check "through-back" offers to stitch it before the back. With `is_unclear` several steps could hold it, for example if there
is batting below the fabric: then the check only says where to look. If the edge would be stitched over a part of it, "through-back" makes it fit on
the fabric instead. With `over_edge` it is a little too large for its tag, or was dragged over the edge, or a part of it lies on the bare film in
the notch of a heart: then it comes last, and the check "over-edge" makes it fit on the fabric. This check also comes if a step was chosen, because
the button "Stitch it before the back" chooses one, too. Only for what somebody wants to have at the end it is silent: that is meant to be over the
edge.
If somebody has chosen a step, the hint about the back is there. If a file has two tags, what lies between them isn't on a tag (`outline_of`).
Between the front and the step with the back the machine always stops. Copies of an applique are made at the same time, step by step, and all
fronts are finished before the first back. This needs a gap between them, see the check "touching", so the page puts the copy of such a design
beside it. If the backs come one after another, the hints name the designs, with their place in the hoop if the names are the same. This is
the place at the machine, also if the design is stitched sideways.

`colors` of an item in the project has a thread for each original color. If several steps of an applique have the same color in the file, each
has a name of its own, for example "#ffffff/2" for the third step. An entry for "#ffffff" is for all of them.

`notes` of an item in the project is what somebody has written about these colors and steps ("gingham, not the cream"), with the same keys. So
a note belongs to the step of the design and not to its place in the list, and copies have it, too. It changes nothing about the stitches: the
page doesn't ask for new ones, and it isn't in the file for the machine. The page (`threadSteps` in `threads.js`) and the printed sheet
(`service.notes_of`) find out in the same way which notes belong to a block. If a note isn't for everything in the block, both say what it is
for (`called`): with two copies in the hoop the wrong fabric could go on the wrong one. If all copies in this block have the same note, it is
there once, with their name (`called_together`). A block with the step of an applique is about this step:
a motif with the same thread doesn't get the note, because it would keep it if it gets another thread. The `notes` in the answer above are
something else: remarks of the converter about a picture.

`machine_name` and `machine_color` are what the machine shows, also for the steps of an applique from Brother's software ("Applique position").
The page, the printed sheet and the machine have to say the same: use these texts, don't work them out again.

All sentences have their lengths in mm, always written as "13 mm" or "60 × 80 mm". Whoever shows them changes that to the unit the user has
chosen (at first inches): the page with `said()` in `state.js`, the sheet with `units.in_unit`. A test looks for sentences where that fails.

A new picture starts with the style "sketch" if it is a photo and "filled" if not (`setUpPictures` in `flow.js`). It is a part of the saved
project before its settings are chosen. The style is always saved: without one it is "filled", as in projects of the first version.
`place.js` decides where new things go in the hoop, and `drop.js` reads folders which are dropped.

"Make several" (`copies.js`) puts so many of the same thing in the hoop as somebody wants, for example four tags with their motifs and names.
What lies on a thing always goes along with it. Things of the same file or text and the same size count as copies which are there already,
whatever lies on them, and stay as they are. What is left of a deleted tag is a thing of its own. If there is nothing else in the hoop, all of them get equal places in rows in its middle, and they
are turned by 90° if there is no room without it. Otherwise nothing which is there moves, and the new ones go to free places. The pictures in
the popover show the stitches which are known already, so nothing is asked from the server until a number is chosen.

An item with an impossible size (see `min_size` and `max_size`, for text it is the height of its capital letters) only has an error in
`items`. The other items are stitched, and the project can be saved.

A newer request for the same project cancels the older one, which gets status 409.  What both need, for example the conversion of
a picture, goes on.  While an item is dragged the page moves its runs itself and asks for new stitches when it is dropped.
When the page gives up a request (`AbortController`) and no other one needs the same work within two seconds, the work ends.
After 40 seconds without a result the answer is 409, too, because WebKit gives up after 60: ask again, the work goes on meanwhile.

`POST /api/style-picture` with a project which has only one picture → PNG of the shapes in thread colors (at most 240 px), without stitches.
It ends with 409 as soon as the stitches of the same project are wanted or the page goes away, so the page can ask for the pictures of all
styles after the preview.

`GET /api/progress/<project id>` → `{"running": bool, "text": "Finding the colors and shapes of “Rex”", "fraction": 0...1, "seconds"}` while
`/api/stitch` is busy.  Converting a picture takes 2 to 20 seconds, on an old Mac up to 40: ask every half second and show the text.
The converter tells its stage with `progress.stage("Finding the colors of {name}", 0.3)`.

`GET /api/fonts` → `{"fonts": [{"id", "name", "size", "min", "max" (capital letter height in mm), "styles": ["script", "bold", ...],
"monogram": bool, "script": bool, "capitals_only": bool, "colors": number of threads, "note": "",
"bold": null | {"size", "min", "max", "note"}}]}`, the best ones first. `GET /api/fonts/<id>/sample?text=Emma` → PNG with transparent background.

Fonts which are made of single lines have `bold`: with `"line": "bold"` in the settings of a text ("thin" without it) the line is about 1 mm
wide, with long stitches like made by hand, and these sizes are used. Other fonts ignore it. `sample?text=Emma&line=bold` shows it.
The page starts with `size`, or with the smallest height which is easy to read on the fabric if this is larger (`readableHeight` in
`lettering.js` has the same rule as `lettering.smallest_height`, and a test compares them for all fonts).
A monogram has capital letters, and with `"small_letters": true` small ones, but not in a circle and not with a font which is `capitals_only`.

`GET /api/projects` → `{"projects": [{"id", "name", "changed" (ISO time), "width", "height"}], "problem": ""}`, `GET|PUT|DELETE /api/projects/<id>`,
`GET /api/projects/<id>/thumbnail`. The page saves after every change (PUT), there is no save button. Deleted projects go to the trash
of the app and `POST /api/projects/<id>/restore` brings them back.  `GET /api/projects?trash=1` lists what is in there.
`problem` tells once that a damaged project was put aside.  The setting `not_used` is a list of at most 500 project ids which the page doesn't
show as deleted projects.  PUT → `{"id", "changed"}`.  A project with things only a newer version knows is refused by GET, because it couldn't be saved again.
A font which isn't in `fonts.py` is such a thing: its letters would be stitched in another one. So no font may ever be taken out of the list.

`GET /api/drives` → `{"drives": [{"id", "name", "free_mb", "ok": bool, "problem": "sentence" | ""}]}`.

`POST /api/export` with `{"project": …, "name": "Emma bib", "to": "drive" | "mac", "drive": id}` →
`{"file": "Emma-bib.pes", "place": "BROTHER" | "Downloads", "safe_to_unplug": bool, "note": ""}`. Projects with a check of level "error"
which can't be stitched are refused.  What only fits into the hoop sideways is turned, and `note` says so.  If the stick is
gone before it was ejected the answer is an error: nobody knows whether the file on it is complete.
`POST /api/reveal` shows the last exported file in the Finder, `POST /api/share` opens the share menu (AirDrop).
`POST /api/sheet?unit=in` (or `mm`) with a project → HTML page to print: picture in real size, threads in order, stabilizer, needle.

## Working on it

```
python -m stitchwell --serve 8765        # only the server, open http://127.0.0.1:8765
python -m stitchwell.tools.contact_sheet out.png pictures/*.png     # look at what the converter does
python -m pytest stitchwell              # also the tests of the page, if Node.js is installed
python -m stitchwell --self-test         # what the installer runs before it replaces the old version
bash stitchwell/mac/try_without_mac.sh /tmp/apps    # build and check both Mac apps on Linux
bash stitchwell/mac/check_on_mac.sh      # on a real Mac: writes a report about what can't be tested elsewhere
```

The report also has a list of what still has to be tried by hand, for example dragging, printing and a real USB stick. When an
installation fails, `install.sh` keeps the new app as `failed.app` in its folder in `~/Library/Caches`, and the check looks at that one.

The window has no console, so `app.py` puts a small script in front of all others in the page.  It sends every error of a script to
`POST /app/error`, and `stitchwell.log` has it with file and line.  `kill -USR2 <process>` writes into `output.log` what every
thread of the app is doing, for the case that it hangs.
