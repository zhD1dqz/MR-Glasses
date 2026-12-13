from math import hypot
from time import monotonic


AREA = (.14, .12, .86, .88)


def normalized(value, low, high):
    return min(1., max(0., (value - low) / (high - low)))


class Cursor:
    """Convert tracked motion and contact edges into Windows pointer events."""

    def __init__(self, pointer):
        self.pointer = pointer
        self.enabled = self.down = False
        self.identity = self.press = None
        self.expected = None
        self.needs_open = True
        self.changed = monotonic()
        self.reason = ""

    def release(self):
        if self.down:
            self.pointer.left(False)
            self.down = False

    def stop(self, reason="已暂停"):
        self.enabled = False
        self.reason = reason
        self.lost()

    def lost(self):
        self.press = self.identity = None
        self.needs_open = True
        self.release()

    def start(self):
        if self.down or self.pointer.buttons_pressed():
            return False
        self.zone = self.pointer.monitor()
        self.expected = self.pointer.position()
        self.enabled = True
        self.changed = monotonic()
        self.lost()
        return True

    def watchdog(self, now):
        if not self.enabled:
            self.release()
        elif now - self.changed > .42:
            self.stop("画面中断，鼠标控制已暂停")
        elif hypot(*(a - b for a, b in zip(self.pointer.position(), self.expected))) > 20:
            self.stop("已切回实体鼠标")

    def map_point(self, x, y):
        left, top, right, bottom = self.zone
        x1, y1, x2, y2 = AREA
        return (left + normalized(x, x1, x2) * (right - left - 1),
                top + normalized(y, y1, y2) * (bottom - top - 1))

    def move(self, target):
        old_x, old_y = self.expected
        dx, dy = target[0] - old_x, target[1] - old_y
        distance = hypot(dx, dy)
        if distance < 2.5:
            return
        gain = min(.82, .22 + distance / 340.)
        position = round(old_x + gain * dx), round(old_y + gain * dy)
        self.pointer.move(*position)
        self.expected = position

    def update(self, now, identity, point, wrist, near, pinched):
        self.changed = now
        if not self.enabled:
            return
        if identity is None or identity is not self.identity:
            self.lost()
            self.identity = identity
        if identity is None:
            return
        if self.needs_open:
            if near or pinched:
                return
            self.needs_open = False

        if self.press is not None:
            started, origin, palm = self.press
            if not pinched:
                if self.down:
                    self.release()
                elif not self.pointer.buttons_pressed():
                    self.pointer.left_click()
                self.press = None
                return
            dx, dy = wrist[0] - palm[0], wrist[1] - palm[1]
            if not self.down and (now - started >= .34 or (now - started >= .11 and hypot(dx, dy) >= .028)):
                if self.pointer.buttons_pressed():
                    self.stop("请先松开实体鼠标按键")
                    return
                self.pointer.left(True)
                self.down = True
            if self.down:
                l,t,r,b = self.zone
                x1,y1,x2,y2 = AREA
                self.move((min(r-1, max(l, origin[0]+dx*(r-l)/(x2-x1))),
                           min(b-1, max(t, origin[1]+dy*(b-t)/(y2-y1)))))
        elif pinched:
            self.press = now, self.expected, wrist
        elif not near:
            self.move(self.map_point(*point))
