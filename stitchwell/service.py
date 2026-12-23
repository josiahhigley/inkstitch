# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Everything the web page asks for, independent of HTTP."""

import ctypes
import json
import logging
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from functools import partial
from math import exp
from pathlib import Path
from threading import Event, Lock, Thread, Timer, current_thread
from time import monotonic
from typing import Any, Callable, Dict, Generic, Iterator, List, Optional, Sequence, Set, Tuple, TypeVar

from lib.utils.threading import ExitThread, check_stop_flag

from . import applique, checks, digitize
from .artwork import Artwork
from .designs import DesignError, load_design
from .engine import ITEM_TAG, Engine, Stitched, StitchedItem, Unit
from .fabrics import Fabric, get_fabric
from .machine import BOBBIN_M, UNITS_PER_MM, MachineBlock, block_threads, bounds, machine_blocks, turned, write_pes
from .miniature import miniature
from .model import Item, PictureSettings, Project, picture_settings, text_settings
from .thread_words import thread_words
from .units import listed
from .uploads import png, prepared_picture

T = TypeVar("T")
logger = logging.getLogger(__name__)

MINUTES_PER_THREAD_CHANGE = 1.5
# share of the time for a picture which is needed to find its shapes
CONVERSION_SHARE = 0.6

# The page gives up a request when it sends a newer one, which arrives a moment later and may need the same work
SECONDS_AFTER_PAGE_LEFT = 2.0
# WebKit gives up after 60 seconds without an answer.  Before that the page has to ask again, and the work goes on.
MAX_SECONDS_FOR_ANSWER = 40.0
SECONDS_TO_ASK_AGAIN = 10.0

# Nobody can stitch what is more than twice as long as the longest hoop, and it would take all memory of the computer
MIN_SIZE_MM, MAX_SIZE_MM = 1.0, 400.0
MISSING_FILE = "Its file is missing. Drop it in again and delete this one."
TOO_SMALL = "This is too small to stitch. Make it larger."
TOO_BIG = "This is far too big for the hoop. Make it smaller."


@dataclass
class Result:
    """What has been found out about a project."""
    stitched: Stitched
    blocks: List[MachineBlock]
    # for each block what has to be done when the machine stops after it, or ""
    hints: List[str]
    stats: checks.Stats
    verdict: Optional[checks.Verdict]
    checks: List[checks.Check]


class StillWorking(ExitThread):
    """It takes too long for one request.  Whoever asks again gets the result."""


class Interrupted(BaseException):
    """Ends the work of another thread.  It isn't an Exception, because the converter goes on after those: an SVG file may have a few
    strange elements."""


class Request:
    """Somebody waits for the stitches of a project."""

    def __init__(self, is_gone: Callable[[], bool] = lambda: False, patience: Optional[float] = None):
        self.is_gone = is_gone
        # how many seconds it goes on when the page is gone
        self.patience = SECONDS_AFTER_PAGE_LEFT if patience is None else patience
        self._gone_since: Optional[float] = None
        self.stop = Event()
        self.started = monotonic()
        # when the work began, maybe for a request before this one
        self.working_since = self.started
        self.text = "Getting ready"
        self.fraction = 0.0
        # how many items need new stitches, and how many of them are finished
        self.jobs = 1
        self.finished = 0

    def follow(self, job: 'ItemJob') -> None:
        """Has to be called again and again while it waits for the job.  Ends with ExitThread if there is no reason to wait."""
        now = monotonic()
        self.text, self.working_since = job.text, min(self.working_since, job.started)
        # a little is left for putting everything together
        self.fraction = max(self.fraction, 0.95 * min((self.finished + job.fraction) / max(self.jobs, 1), 1))
        if not self.is_gone():
            self._gone_since = None
        elif self._gone_since is None:
            self._gone_since = now
        elif now - self._gone_since >= self.patience:
            raise ExitThread()
        if now - self.started > MAX_SECONDS_FOR_ANSWER:
            raise StillWorking("It takes a bit longer. Please wait.")


class Service:
    def __init__(self, files_dir: str):
        self.files_dir = Path(files_dir)
        self.files_dir.mkdir(parents=True, exist_ok=True)
        self.engine = SharedEngine(self.find_file, self.digitize)
        self._artworks: Cache[Artwork] = Cache(20)
        self._results: Cache[Result] = Cache(6)
        self._requests: Dict[str, Request] = {}
        self._lock = Lock()

    # files are stored under their id: "<hash>.<extension>"
    def find_file(self, file_id: str) -> str:
        path = self.files_dir / Path(file_id).name
        if not file_id or not path.is_file():
            raise FileNotFoundError(MISSING_FILE)
        return str(path)

    def digitize(self, item: Item, fabric: Fabric) -> Artwork:
        settings = _without_angles(picture_settings(item))
        key = _artwork_key(item, fabric)
        artwork = self._artworks.get(key)
        if artwork is None:
            path = prepared_picture(self.find_file(item.file))
            with _stopped_anywhere():
                artwork = digitize.digitize(path, item.width, settings, fabric)
            self._artworks.put(key, artwork)
        return artwork

    def _part_of(self, item: Item, fabric: Fabric) -> Optional[List[float]]:
        """What the design covers of the picture.  None if it isn't known any more, or for something else."""
        artwork = self._artworks.get(_artwork_key(item, fabric)) if item.type == "picture" else None
        return artwork.part if artwork and artwork.shapes else None

    def stitch(self, project: Project) -> Stitched:
        return self.engine.stitch(project)

    def result(self, project: Project) -> Result:
        key = _content(project)
        result = self._results.get(key)
        if result is None:
            stitched = self.stitch(project)
            blocks = machine_blocks(stitched.plan, ITEM_TAG)
            stats = _stats(blocks, project)
            stats.topping = checks.topping(get_fabric(project.fabric), stitched)
            hints = _stop_hints(stitched, blocks, checks.must_be_turned(project.hoop, stats))
            result = _judged(stitched, blocks, hints, stats)
            self._results.put(key, result)
        elif result.stitched.project.fabric_color != project.fabric_color:
            # the stitches are the same, but dark thread can't be seen on dark fabric
            result = _judged(replace(result.stitched, project=project), result.blocks, result.hints, result.stats)
            self._results.put(key, result)
        # Another project may have the same stitches, or this one had another name
        return replace(result, stitched=replace(result.stitched, project=project))

    def preview(self, project: Project) -> Dict[str, Any]:
        result = self.result(project)
        fabric = get_fabric(project.fabric)
        parts = {item.id: self._part_of(item, fabric) for item in project.items}
        called, together = _called(result), _called_together(result)
        return {
            "blocks": [{**data, "minutes": round(block.minutes(fabric.speed), 2), "hint": hint}
                       for data, block, hint in zip(blocks_to_json(result.blocks), result.blocks, result.hints)],
            "stats": asdict(result.stats),
            "checks": [asdict(check) for check in result.checks],
            "verdict": asdict(result.verdict) if result.verdict else None,
            "items": {item_id: {
                "width": round(item.size[0], 2), "height": round(item.size[1], 2),
                "natural_width": round(item.natural_size[0], 2), "natural_height": round(item.natural_size[1], 2),
                "colors": item.colors, "threads": _threads_of(result.stitched, item_id), "called": called[item_id],
                "called_together": together[item_id],
                "notes": item.notes, "errors": item.errors,
                "grade": item.grade, "advice": item.advice, "background_removed": item.background_removed, "part": parts.get(item_id),
                "steps": [{"step": unit.step, "color": unit.source_color} for unit in _applique_units(result.stitched, item_id)],
                "on_applique": asdict(result.stitched.on_applique[item_id]) if item_id in result.stitched.on_applique else None,
            } for item_id, item in result.stitched.items.items()},
        }

    def preview_newest(self, project: Project, is_gone: Callable[[], bool] = lambda: False) -> Dict[str, Any]:
        """Like preview, but only for the newest request for this project: the older ones end with ExitThread.

        is_gone tells whether nobody waits for the answer any more."""
        request = Request(is_gone)
        request.jobs = self.engine.count_new_items(project)
        with _stoppable(request), self.engine.interest(project):
            # The older request is stopped after this one has told what it needs, so work which is needed by both goes on.
            with self._lock:
                older = [self._requests.get(name) for name in (project.id, _for_styles(project))]
                self._requests[project.id] = request
            for other in older:
                if other:
                    other.stop.set()
            try:
                return self.preview(project)
            finally:
                with self._lock:
                    if self._requests.get(project.id) is request:
                        del self._requests[project.id]

    def style_picture(self, project: Project, is_gone: Callable[[], bool] = lambda: False) -> bytes:
        """What the converter makes of the only picture in the project as a small PNG file, without stitches: they take much longer.

        It ends with ExitThread as soon as somebody wants the stitches of the project or nobody waits for it any more."""
        [item] = project.items
        request = Request(is_gone, 0)
        name = _for_styles(project)
        with _stoppable(request):
            with self._lock:
                self._requests[name] = request
            try:
                artwork = self.engine.find_shapes(item, get_fabric(project.fabric))
            finally:
                with self._lock:
                    if self._requests.get(name) is request:
                        del self._requests[name]
        return png(miniature(artwork, item.colors, project.fabric_color))

    def progress(self, project_id: str) -> Dict[str, Any]:
        with self._lock:
            request = self._requests.get(project_id)
        if request is None:
            return {"running": False, "text": "", "fraction": 1.0, "seconds": 0.0}
        return {"running": True, "text": request.text, "fraction": round(request.fraction, 3),
                "seconds": round(monotonic() - request.working_since, 1)}

    def blocks_for_machine(self, project: Project) -> List[MachineBlock]:
        """The stitches as they are written: what only fits into the hoop sideways is turned."""
        result = self.result(project)
        return turned(result.blocks) if checks.must_be_turned(project.hoop, result.stats) else result.blocks

    def write(self, project: Project, path: str) -> None:
        write_pes(path, self.blocks_for_machine(project), project.name)


@contextmanager
def _stoppable(request: Request) -> Iterator[None]:
    """The stitch engine looks for a stop event of its thread."""
    thread = current_thread()
    setattr(thread, "stop", request.stop)
    setattr(thread, "request", request)
    try:
        yield
    finally:
        delattr(thread, "stop")
        delattr(thread, "request")


# --------------------------------------------------------------------------------------------- one engine for everybody

class ItemJob(Thread):
    """Makes the stitches of one item.  It stops when nobody waits for it any more."""

    def __init__(self, engine: 'SharedEngine', key: str, item: Item, fabric: Fabric):
        super().__init__(daemon=True, name=f"item {item.name}")
        self.engine, self.key, self.item, self.fabric = engine, key, item, fabric
        self.stop = Event()
        self.waiting = 0
        self.finished = Event()
        self.result: Optional[StitchedItem] = None
        self.error: Optional[BaseException] = None
        self.name_for_user = item.name or text_settings(item).text or "your picture"
        self.text = {"text": f"Writing “{self.name_for_user}” in stitches", "design": f"Reading “{self.name_for_user}”"}.get(
            item.type, f"Finding the colors and shapes of “{self.name_for_user}”")
        self.started = monotonic()
        # None while the shapes of a picture are searched, nobody knows how long that takes
        self.done: Optional[float] = None
        self.stage_done = 0.0
        self.stage_started = self.started
        # the stop event isn't enough to end what it does now
        self.can_be_interrupted = False

    def work(self) -> None:
        self.result = self.engine.make(self.item, self.fabric)

    def run(self) -> None:
        try:
            self.work()
        except Interrupted:
            self.error = ExitThread()
        except BaseException as error:
            self.error = error
        finally:
            self.engine.job_is_finished(self)
            self.finished.set()

    @property
    def fraction(self) -> float:
        if self.done is not None:
            return self.done
        expected = 1 - exp(-(monotonic() - self.stage_started) / self.engine.conversion_seconds)
        if self.stage_done:
            # the next stage tells more
            expected *= 0.3
        return CONVERSION_SHARE * (self.stage_done + (1 - self.stage_done) * expected)

    def on_stage(self, text: str, fraction: float) -> None:
        """See progress.py."""
        self.text = text.replace("{name}", f"“{self.name_for_user}”")
        self.stage_done, self.stage_started = min(max(fraction, 0.0), 1.0), monotonic()

    def end(self) -> None:
        self.stop.set()
        if self.can_be_interrupted and self.ident is not None:
            ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(self.ident), ctypes.py_object(Interrupted))


class ShapesJob(ItemJob):
    """Only finds the shapes of a picture."""
    artwork: Optional[Artwork] = None

    def work(self) -> None:
        self.artwork = self.engine.digitize(self.item, self.fabric)


@contextmanager
def _stopped_anywhere() -> Iterator[None]:
    """Code which doesn't look at the stop event ends, too, as soon as it is between two lines of Python.

    Only for code which computes something and doesn't share anything with other threads."""
    job = current_thread()
    if not isinstance(job, ItemJob):
        yield
        return
    job.can_be_interrupted = True
    try:
        # it may have been stopped just before
        check_stop_flag()
        yield
    finally:
        job.can_be_interrupted = False
        ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(job.ident or 0), None)
    check_stop_flag()


class _Counted(List[Unit]):
    """Tells how far the stitching of the units is."""

    def __iter__(self) -> Iterator[Unit]:
        job = current_thread()
        for index, unit in enumerate(super().__iter__()):
            if isinstance(job, ItemJob):
                job.done = max(job.done or 0, CONVERSION_SHARE + (1 - CONVERSION_SHARE) * index / len(self))
            yield unit


class SharedEngine(Engine):
    """An engine for several threads.  Every item is stitched only once, even if several requests need it."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._jobs: Dict[str, ItemJob] = {}
        self._job_lock = Lock()
        self._stitched: Cache[StitchedItem] = Cache(self.CACHE_SIZE)
        # how long it took to find the shapes in the last pictures
        self.conversion_seconds = 4.0

    def count_new_items(self, project: Project) -> int:
        fabric = get_fabric(project.fabric)
        return len({key for key in (_item_key(item, fabric) for item in project.items if not item.hidden) if self._stitched.get(key) is None})

    @contextmanager
    def interest(self, project: Project) -> Iterator[None]:
        """Don't stop the work on these items."""
        keys = {_item_key(item, get_fabric(project.fabric)) for item in project.items if not item.hidden}
        with self._job_lock:
            jobs = [self._jobs[key] for key in keys if key in self._jobs]
            for job in jobs:
                job.waiting += 1
        try:
            yield
        finally:
            for job in jobs:
                self._leave(job)

    def _stitch_item(self, item: Item, fabric: Fabric) -> StitchedItem:
        key = _item_key(item, fabric)
        while True:
            with self._job_lock:
                job = self._jobs.get(key)
                if job is None:
                    job = self._jobs[key] = ItemJob(self, key, item, fabric)
                    job.start()
                job.waiting += 1
            try:
                self._wait(job)
            except StillWorking:
                self._keep_working(job)
                raise
            finally:
                self._leave(job)
            if job.result is not None:
                return job.result
            if not isinstance(job.error, ExitThread):
                raise job.error or RuntimeError("no stitches")
            # It has been stopped just before we wanted to wait for it.  Try again.
            check_stop_flag()

    def find_shapes(self, item: Item, fabric: Fabric) -> Artwork:
        """Nobody else gets this result, but the converter remembers it for the case that stitches are wanted next."""
        _check_size(item)
        job = ShapesJob(self, "", item, fabric)
        job.waiting = 1
        job.start()
        try:
            self._wait(job)
        finally:
            self._leave(job)
        if job.artwork is None:
            raise job.error or RuntimeError("no shapes")
        return job.artwork

    def _wait(self, job: ItemJob) -> None:
        request = getattr(current_thread(), "request", None)
        while True:
            check_stop_flag()
            if request is not None:
                request.follow(job)
            if job.finished.wait(0.05):
                break
        if request is not None:
            request.finished += 1
            request.text = "Putting the threads in order"

    def _keep_working(self, job: ItemJob) -> None:
        """Somebody will ask for this again in a moment."""
        with self._job_lock:
            job.waiting += 1
        timer = Timer(SECONDS_TO_ASK_AGAIN, self._leave, (job,))
        timer.daemon = True
        timer.start()

    def _leave(self, job: ItemJob) -> None:
        with self._job_lock:
            job.waiting -= 1
            if not job.waiting and not job.finished.is_set():
                job.end()
                if self._jobs.get(job.key) is job:
                    del self._jobs[job.key]

    def stitch_item(self, item: Item, fabric: Fabric) -> StitchedItem:
        key = _item_key(item, fabric)
        stitched_item = self._stitched.get(key)
        if stitched_item is None:
            stitched_item = self._stitch_item(replace(item, x=0.0, y=0.0), fabric)
            self._stitched.put(key, stitched_item)
        return stitched_item

    def make(self, item: Item, fabric: Fabric) -> StitchedItem:
        return super()._stitch_item(item, fabric)

    def job_is_finished(self, job: ItemJob) -> None:
        with self._job_lock:
            if self._jobs.get(job.key) is job:
                del self._jobs[job.key]

    def _stitch_design(self, item: Item, fabric: Fabric, result: StitchedItem) -> None:
        _check_size(item)
        with _plain_errors("This design could not be read. Try another format of it, PES works best."):
            super()._stitch_design(item, fabric, result)
        if not load_design(self.find_file(item.file)).has_colors:
            result.notes.append(checks.NO_COLORS)

    def _stitch_text(self, item: Item, fabric: Fabric, result: StitchedItem) -> None:
        _check_size(item)
        with _plain_errors("This text could not be stitched. Try another font."):
            super()._stitch_text(item, fabric, result)

    def _stitch_picture(self, item: Item, fabric: Fabric, result: StitchedItem) -> None:
        _check_size(item)
        start = monotonic()
        with _plain_errors("This picture could not be turned into stitches. Try other settings or another picture."):
            super()._stitch_picture(item, fabric, result)
        self.conversion_seconds = 0.5 * self.conversion_seconds + 0.5 * max(monotonic() - start, 1.0)
        job = current_thread()
        if isinstance(job, ItemJob):
            job.done = CONVERSION_SHARE
            job.text = f"Laying the stitches for “{job.name_for_user}”"
        result.units = _Counted(result.units)


def _check_size(item: Item) -> None:
    if item.type != "text" and not item.width:
        # the natural size
        return
    size = text_settings(item).height if item.type == "text" else item.width
    if not MIN_SIZE_MM <= size <= MAX_SIZE_MM:
        raise ValueError(TOO_SMALL if size < MIN_SIZE_MM else TOO_BIG)


@contextmanager
def _plain_errors(message: str) -> Iterator[None]:
    """What went wrong in words for the user.  Everything the app didn't expect only goes to the log."""
    try:
        yield
    except ExitThread:
        raise
    except Exception as error:
        text = str(error)
        if isinstance(error, (ValueError, FileNotFoundError, DesignError)) and text[:1].isupper() and text.endswith("."):
            raise
        logger.exception("unexpected problem with an item")
        raise ValueError(message) from error


def _artwork_key(item: Item, fabric: Fabric) -> str:
    return json.dumps([item.file, item.width, asdict(_without_angles(picture_settings(item))), fabric.id], sort_keys=True)


def _item_key(item: Item, fabric: Fabric) -> str:
    return json.dumps([item.type, item.file, item.rotation, item.mirrored, item.width, item.settings, fabric.id], sort_keys=True)


class Cache(Generic[T]):
    """The results which were used last."""

    def __init__(self, size: int):
        self.size = size
        self._values: "OrderedDict[str, T]" = OrderedDict()
        self._lock = Lock()

    def get(self, key: str) -> Optional[T]:
        with self._lock:
            if key in self._values:
                self._values.move_to_end(key)
            return self._values.get(key)

    def put(self, key: str, value: T) -> None:
        with self._lock:
            self._values[key] = value
            self._values.move_to_end(key)
            while len(self._values) > self.size:
                self._values.popitem(last=False)


def _judged(stitched: Stitched, blocks: List[MachineBlock], hints: List[str], stats: checks.Stats) -> Result:
    found = checks.run_checks(stitched, stats, blocks)
    return Result(stitched, blocks, hints, stats, checks.verdict(stitched, stats, found), found)


def _content(project: Project) -> str:
    """Everything which changes the stitches."""
    data = project.to_dict()
    for name in ("name", "id", "fabric_color"):
        del data[name]
    for item in data["items"]:
        del item["notes"]
    return json.dumps(data, sort_keys=True)


def _for_styles(project: Project) -> str:
    """The name of the request for the small pictures of the styles"""
    return f"{project.id} styles"


def _without_angles(settings: PictureSettings) -> PictureSettings:
    # they are applied later, so changing them doesn't need a new conversion
    settings.angles = {}
    return settings


# ---------------------------------------------------------------------------------------------------------- numbers

def blocks_to_json(blocks: List[MachineBlock]) -> List[Dict[str, Any]]:
    """One block for each thread or stop.  Points are [x, y, x, y, ...] in mm."""
    result = []
    for block, thread, words in zip(blocks, block_threads(blocks), thread_words(blocks)):
        result.append({
            "color": block.color, "machine_name": thread.name, "machine_color": thread.color,
            "looks": words.looks, "shade": words.shade, "number": words.number,
            "stop": block.stop, "trims": block.trims, "stitches": block.stitches,
            "thread_length": round(block.thread_lengths[0], 1),
            "runs": [{"item": owner or None, "points": (points.ravel() / UNITS_PER_MM).tolist()}
                     for run in block.runs for owner, points in run.pieces()],
        })
    return result


def _stop_hints(stitched: Stitched, blocks: List[MachineBlock], is_turned: bool) -> List[str]:
    """What has to be done with the fabric after each block.  is_turned: the file for the machine is"""
    items = {item.id: item for item in stitched.project.items if item.id in stitched.items}
    entries = {item_id: [unit.applique for unit in units] for item_id in items if (units := _applique_units(stitched, item_id))}
    decorations: Dict[str, List[str]] = {}
    for item_id, place in stitched.on_applique.items():
        if place.before_step is not None:
            decorations.setdefault(place.applique, []).append(item_id)
    natural = {item_id: stitched.items[item_id].natural_size[0] for item_id in entries}
    scales = {item_id: (items[item_id].width or width) / width for item_id, width in natural.items() if width}
    return applique.stop_hints(blocks, entries, decorations, {item_id: checks.name_of(items[item_id]) for item_id in entries}, scales,
                               is_turned)


def _applique_units(stitched: Stitched, item_id: str) -> List[Unit]:
    """The steps of an applique which are stitched, in their order.  Nothing for other items."""
    item = next(item for item in stitched.project.items if item.id == item_id)
    # a color which is left out has an entry without a thread
    return [unit for unit in stitched.items[item_id].units
            if unit.covered is not None and item.colors.get(item.key_of(unit.source_color) or "", unit.color) is not None]


def _threads_of(stitched: Stitched, item_id: str) -> Dict[str, str]:
    """The thread for each original color of an item which is stitched"""
    return {unit.source_color: unit.color for unit in stitched.units if unit.item.id == item_id}


def _called(result: Result) -> Dict[str, str]:
    """What each item is called if a note is only about this one, with its place in the hoop if another one has the same name"""
    project = result.stitched.project
    items = [item for item in project.items if item.id in result.stitched.items]
    return applique.called_in_notes({item.id: checks.name_of(item) for item in items}, {item.id: (item.x, item.y) for item in items},
                                    checks.must_be_turned(project.hoop, result.stats))


def _called_together(result: Result) -> Dict[str, str]:
    """What each item is called if a note is about all copies of it"""
    return applique.called_together({item.id: checks.name_of(item) for item in result.stitched.project.items if item.id in result.stitched.items})


def notes_of(result: Result) -> List[List[Tuple[str, str]]]:
    """What somebody has written about the colors and steps in each block: what the note is about, or "" for all of it, and the note.
    threads.js does the same for the page."""
    stitched = result.stitched
    items = {item.id: item for item in stitched.project.items}
    steps = {item_id: [unit.source_color for unit in _applique_units(stitched, item_id)] for item_id in stitched.items}
    threads = {item_id: _threads_of(stitched, item_id) for item_id in stitched.items}
    called, together = _called(result), _called_together(result)
    notes = []
    for block in result.blocks:
        sources: List[Tuple[str, str]] = []
        tags = set()
        for item_id in dict.fromkeys(owner for run in block.runs for owner, _points in run.pieces() if owner):
            if steps[item_id]:
                # the machine stops between the steps of an applique, so each block has only one of them
                sources.append((item_id, steps[item_id].pop(0)))
                tags.add(item_id)
            else:
                sources += [(item_id, source) for source in stitched.items[item_id].colors if threads[item_id].get(source) == block.color]
        about: Dict[str, List[str]] = {}
        # Copies take turns, so that the way is short.  The notes have the same order at every stop.
        for item_id, source in sorted(sources, key=lambda use: (items[use[0]].y, items[use[0]].x)):
            if note := items[item_id].note_of(source):
                about.setdefault(note, []).append(item_id)
        # a block with the step of a tag is about this step, a motif on the tag only has the same thread
        main = tags or {item_id for item_id, _source in sources}
        names = partial(_names_of, row={item_id for item_id, _source in sources}, called=called, together=together)
        notes.append([("" if main <= set(owners) else listed(names(owners)), note) for note, owners in about.items()])
    return notes


def _names_of(items: Sequence[str], row: Set[str], called: Dict[str, str], together: Dict[str, str]) -> List[str]:
    """Each of them with its place, but only one name for all copies in this row"""
    names = []
    for item_id in items:
        copies = {other for other in row if together[other] == together[item_id]}
        names.append(together[item_id] if len(copies) > 1 and copies <= set(items) else called[item_id])
    return list(dict.fromkeys(names))


def _stats(blocks: List[MachineBlock], project: Project) -> checks.Stats:
    fabric = get_fabric(project.fabric)
    stats = checks.Stats(stabilizer=checks.stabilizer(fabric))
    if not blocks:
        return stats
    left, top, right, bottom = bounds(blocks)
    stats.stitches = sum(block.stitches for block in blocks)
    stats.bounds = [value / UNITS_PER_MM for value in (left, top, right, bottom)]
    stats.width, stats.height = (right - left) / UNITS_PER_MM, (bottom - top) / UNITS_PER_MM
    stats.thread_changes = max(len(blocks) - 1, 0)
    stats.trims = sum(block.trims for block in blocks)
    minutes = [block.minutes(fabric.speed) for block in blocks]
    stats.stitching_minutes, stats.longest_minutes = round(sum(minutes), 1), round(max(minutes), 1)
    stats.changing_minutes = stats.thread_changes * MINUTES_PER_THREAD_CHANGE
    stats.minutes = max(1, round(sum(minutes) + stats.changing_minutes))
    top, bobbin = (sum(lengths) for lengths in zip(*(block.thread_lengths for block in blocks)))
    stats.thread_length, stats.bobbin_length, stats.bobbins = round(top, 1), round(bobbin, 1), round(bobbin / BOBBIN_M, 2)
    stats.stiffness = checks.stiffness(blocks, fabric)
    stats.stabilizer = checks.stabilizer(fabric, stats.stitches)
    stats.offset = checks.offset_on_machine(project.hoop, stats)
    return stats
