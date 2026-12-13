import ctypes as c
from ctypes import wintypes as w


user = c.WinDLL('user32', use_last_error=True)
kernel = c.WinDLL('kernel32', use_last_error=True)
shell = c.WinDLL('shell32', use_last_error=True)
LRESULT = c.c_ssize_t
UINT_PTR = c.c_size_t
WNDPROC = c.WINFUNCTYPE(LRESULT, w.HWND, w.UINT, w.WPARAM, w.LPARAM)


def bind(dll, name, result, *args):
    function = getattr(dll, name)
    function.restype = result
    function.argtypes = args
    return function


class MouseInput(c.Structure):
    _fields_ = [('dx', w.LONG), ('dy', w.LONG), ('data', w.DWORD), ('flags', w.DWORD),
                ('time', w.DWORD), ('extra', UINT_PTR)]


class Input(c.Structure):
    _fields_ = [('kind', w.DWORD), ('mouse', MouseInput)]


class MonitorInfo(c.Structure):
    _fields_ = [('size', w.DWORD), ('monitor', w.RECT), ('work', w.RECT), ('flags', w.DWORD)]


class WindowsPointer:
    def __init__(self):
        awareness = getattr(user, 'SetProcessDpiAwarenessContext', None)
        if awareness:
            awareness.argtypes = [w.HANDLE]
            awareness.restype = w.BOOL
            awareness(c.c_void_p(-4))
        else:
            user.SetProcessDPIAware()
        self.get_pos = bind(user, 'GetCursorPos', w.BOOL, c.POINTER(w.POINT))
        self.set_pos = bind(user, 'SetCursorPos', w.BOOL, c.c_int, c.c_int)
        self.send = bind(user, 'SendInput', w.UINT, w.UINT, c.POINTER(Input), c.c_int)
        self.get_key = bind(user, 'GetAsyncKeyState', c.c_short, c.c_int)
        self.find_monitor = bind(user, 'MonitorFromPoint', w.HANDLE, w.POINT, w.DWORD)
        self.monitor_info = bind(user, 'GetMonitorInfoW', w.BOOL, w.HANDLE, c.POINTER(MonitorInfo))

    def position(self):
        point = w.POINT()
        if not self.get_pos(c.byref(point)):
            raise c.WinError(c.get_last_error())
        return point.x, point.y

    def monitor(self):
        point = w.POINT(*self.position())
        info = MonitorInfo()
        info.size = c.sizeof(info)
        if not self.monitor_info(self.find_monitor(point, 2), c.byref(info)):
            raise c.WinError(c.get_last_error())
        area = info.monitor
        return area.left, area.top, area.right, area.bottom

    def move(self, x, y):
        if not self.set_pos(x, y):
            raise c.WinError(c.get_last_error())

    def buttons_pressed(self):
        return any(self.get_key(i) & 0x8000 for i in (1, 2, 4))

    def _event(self, *records):
        inputs = (Input * len(records))(*(Input(0, MouseInput(0, 0, data & 0xffffffff, flags, 0, 0))
                                         for flags, data in records))
        if self.send(len(records), inputs, c.sizeof(Input)) != len(records):
            raise OSError('Windows refused pointer input')

    def left(self, down):
        self._event((0x0002 if down else 0x0004, 0))

    def _click(self, down, up):
        try:
            self._event((down, 0), (up, 0))
        except OSError:
            self._event((up, 0))
            raise

    def left_click(self): self._click(0x0002, 0x0004)
    def right_click(self): self._click(0x0008, 0x0010)

    def scroll(self, notches):
        self._event((0x0800, notches * 120))


class WindowClass(c.Structure):
    _fields_ = [('style', w.UINT), ('proc', WNDPROC), ('class_extra', c.c_int), ('window_extra', c.c_int),
                ('instance', w.HINSTANCE), ('icon', w.HICON), ('cursor', w.HANDLE), ('brush', w.HBRUSH),
                ('menu', w.LPCWSTR), ('name', w.LPCWSTR)]


class Guid(c.Structure):
    _fields_ = [('one', w.DWORD), ('two', w.WORD), ('three', w.WORD), ('four', w.BYTE * 8)]


class TrayIcon(c.Structure):
    _fields_ = [('size', w.DWORD), ('window', w.HWND), ('id', w.UINT), ('flags', w.UINT),
                ('callback', w.UINT), ('icon', w.HICON), ('tip', w.WCHAR * 128),
                ('state', w.DWORD), ('state_mask', w.DWORD), ('info', w.WCHAR * 256),
                ('timeout_version', w.UINT), ('info_title', w.WCHAR * 64), ('info_flags', w.DWORD),
                ('guid', Guid), ('balloon_icon', w.HICON)]


class Tray:
    def __init__(self, control, open_panel):
        self.control = control
        self.open_panel = open_panel
        self.icon_data = TrayIcon()
        self.callback_message = 0x8001
        self.restart_message = bind(user, 'RegisterWindowMessageW', w.UINT, w.LPCWSTR)('TaskbarCreated')
        self.default = bind(user, 'DefWindowProcW', LRESULT, w.HWND, w.UINT, w.WPARAM, w.LPARAM)
        self.notify = bind(shell, 'Shell_NotifyIconW', w.BOOL, w.DWORD, c.POINTER(TrayIcon))
        self.destroy = bind(user, 'DestroyWindow', w.BOOL, w.HWND)
        self.set_timer = bind(user, 'SetTimer', UINT_PTR, w.HWND, UINT_PTR, w.UINT, c.c_void_p)
        self.register_hotkey = bind(user, 'RegisterHotKey', w.BOOL, w.HWND, c.c_int, w.UINT, w.UINT)
        self.unregister_hotkey = bind(user, 'UnregisterHotKey', w.BOOL, w.HWND, c.c_int)
        self.proc = WNDPROC(self.window_proc)
        self.tooltip = ''

    def run(self, should_quit):
        instance = bind(kernel, 'GetModuleHandleW', w.HMODULE, w.LPCWSTR)(None)
        icon = bind(user, 'LoadIconW', w.HICON, w.HINSTANCE, c.c_void_p)(None, 32512)
        name = 'PinchMouseNotificationWindow'
        window_class = WindowClass(0, self.proc, 0, 0, instance, icon, None, None, None, name)
        if not bind(user, 'RegisterClassW', w.ATOM, c.POINTER(WindowClass))(c.byref(window_class)):
            raise c.WinError(c.get_last_error())
        create = bind(user, 'CreateWindowExW', w.HWND, w.DWORD, w.LPCWSTR, w.LPCWSTR, w.DWORD,
                      c.c_int, c.c_int, c.c_int, c.c_int, w.HWND, w.HMENU, w.HINSTANCE, c.c_void_p)
        hwnd = create(0, name, '手势鼠标', 0, 0, 0, 0, 0, None, None, instance, None)
        if not hwnd:
            raise c.WinError(c.get_last_error())
        self.icon_data = TrayIcon(c.sizeof(TrayIcon), hwnd, 1, 7, self.callback_message, icon, '手势鼠标 · 已暂停')
        self.notify(0, c.byref(self.icon_data))
        for identifier, key in ((1, 0x77), (2, 0x78)):
            if self.register_hotkey(hwnd, identifier, 0x4003, key):
                self.control.hotkeys.append(identifier)
        self.should_quit = should_quit
        if not self.set_timer(hwnd, 1, 90, None):
            self.destroy(hwnd)
            raise c.WinError(c.get_last_error())
        message = w.MSG()
        get = bind(user, 'GetMessageW', c.c_int, c.POINTER(w.MSG), w.HWND, w.UINT, w.UINT)
        translate = bind(user, 'TranslateMessage', w.BOOL, c.POINTER(w.MSG))
        dispatch = bind(user, 'DispatchMessageW', LRESULT, c.POINTER(w.MSG))
        while get(c.byref(message), None, 0, 0) > 0:
            translate(c.byref(message))
            dispatch(c.byref(message))

    def window_proc(self, hwnd, message, wp, lp):
        if message == self.callback_message:
            if lp == 0x0205:
                self._menu(hwnd)
            elif lp == 0x0203:
                self.open_panel()
            return 0
        if message == 0x0312:
            if wp == 1:
                self.control.toggle()
            elif wp == 2:
                self.control.pause()
            return 0
        if message == 0x0113:
            if self.should_quit.is_set():
                self.destroy(hwnd)
                return 0
            self.control.watchdog()
            tip = '手势鼠标 · ' + ('运行中' if self.control.state()['enabled'] else '已暂停')
            if tip != self.tooltip:
                self.tooltip = tip
                self.icon_data.tip = tip
                self.notify(1, c.byref(self.icon_data))
            return 0
        if message == self.restart_message:
            self.notify(0, c.byref(self.icon_data))
            return 0
        if message == 2:
            self.control.pause()
            self.notify(2, c.byref(self.icon_data))
            for identifier in self.control.hotkeys:
                self.unregister_hotkey(hwnd, identifier)
            user.PostQuitMessage(0)
            return 0
        return self.default(hwnd, message, wp, lp)

    def _menu(self, hwnd):
        menu = bind(user, 'CreatePopupMenu', w.HMENU)()
        if not menu:
            return
        append = bind(user, 'AppendMenuW', w.BOOL, w.HMENU, w.UINT, UINT_PTR, w.LPCWSTR)
        track = bind(user, 'TrackPopupMenu', w.UINT, w.HMENU, w.UINT, c.c_int, c.c_int, c.c_int, w.HWND, c.c_void_p)
        append(menu, 0, 1, '打开控制面板')
        append(menu, 0, 2, '暂停鼠标')
        append(menu, 0, 3, '退出手势鼠标')
        point = w.POINT()
        bind(user, 'GetCursorPos', w.BOOL, c.POINTER(w.POINT))(c.byref(point))
        bind(user, 'SetForegroundWindow', w.BOOL, w.HWND)(hwnd)
        command = track(menu, 0x0102, point.x, point.y, 0, hwnd, None)
        bind(user, 'DestroyMenu', w.BOOL, w.HMENU)(menu)
        if command == 1:
            self.open_panel()
        elif command == 2:
            self.control.pause()
        elif command == 3:
            self.destroy(hwnd)
