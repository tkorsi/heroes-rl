/*
 * hotactl: a small controller that runs inside a research instance's Wine prefix, beside the game.
 *
 * It reads one command per line on standard input and answers on standard output with lines that end
 * in "ok ..." or "err ...". It only uses what any Windows program may: it lists windows, copies a
 * window's pixels (what the player sees), and sends mouse and keyboard input. It never reads or writes
 * another process's memory and never changes a file of the game.
 *
 *   windows                     list top-level windows: W hwnd pid visible x y w h class|title
 *   screen                      the screen size
 *   capture HWND PATH           the window's client area as a 32-bit BMP (GetDC + BitBlt); HWND 0: the screen
 *   print HWND PATH             the same through PrintWindow
 *   move X Y | click X Y | rclick X Y | down X Y | up X Y     screen coordinates, through SendInput
 *   pclick HWND X Y             client coordinates, posted as messages to the window
 *   key VK | keydown VK | keyup VK                            virtual-key codes, through SendInput
 *   type TEXT                   Unicode characters, through SendInput
 *   pchar HWND CODE             a WM_CHAR posted to the window
 *   front HWND | foreground     bring a window forward | which window is in front
 *   mkwin                       create a test window painted in four colored quarters
 *   sleep MS | quit             (sleep keeps this program's own windows answering)
 *
 * Built without a C library or Windows headers: the declarations below are the Win32 ABI.
 */
typedef unsigned int UINT;
typedef unsigned long DWORD;
typedef int BOOL;
typedef long LONG;
typedef unsigned short WORD;
typedef unsigned char BYTE;
typedef void *HANDLE, *HWND, *HDC, *HGDIOBJ, *HBITMAP;
typedef unsigned int WPARAM;
typedef long LPARAM;
typedef struct { LONG left, top, right, bottom; } RECT;
typedef struct { LONG x, y; } POINT;
typedef BOOL (__stdcall *WNDENUMPROC)(HWND, LPARAM);

#define WINAPI __stdcall
#define IMPORT __declspec(dllimport)

IMPORT HANDLE WINAPI GetStdHandle(DWORD);
IMPORT BOOL WINAPI ReadFile(HANDLE, void *, DWORD, DWORD *, void *);
IMPORT BOOL WINAPI WriteFile(HANDLE, const void *, DWORD, DWORD *, void *);
IMPORT HANDLE WINAPI CreateFileA(const char *, DWORD, DWORD, void *, DWORD, DWORD, HANDLE);
IMPORT BOOL WINAPI CloseHandle(HANDLE);
IMPORT void WINAPI Sleep(DWORD);
IMPORT void WINAPI ExitProcess(UINT);
IMPORT DWORD WINAPI GetLastError(void);
IMPORT BOOL WINAPI EnumWindows(WNDENUMPROC, LPARAM);
IMPORT DWORD WINAPI GetWindowThreadProcessId(HWND, DWORD *);
IMPORT int WINAPI GetClassNameA(HWND, char *, int);
IMPORT int WINAPI GetWindowTextA(HWND, char *, int);
IMPORT BOOL WINAPI GetWindowRect(HWND, RECT *);
IMPORT BOOL WINAPI GetClientRect(HWND, RECT *);
IMPORT BOOL WINAPI IsWindowVisible(HWND);
IMPORT BOOL WINAPI PostMessageA(HWND, UINT, WPARAM, LPARAM);
IMPORT UINT WINAPI SendInput(UINT, void *, int);
IMPORT BOOL WINAPI SetCursorPos(int, int);
IMPORT BOOL WINAPI SetForegroundWindow(HWND);
IMPORT HWND WINAPI GetForegroundWindow(void);
IMPORT int WINAPI GetSystemMetrics(int);
IMPORT HDC WINAPI GetDC(HWND);
IMPORT int WINAPI ReleaseDC(HWND, HDC);
IMPORT BOOL WINAPI PrintWindow(HWND, HDC, UINT);
IMPORT int __cdecl wsprintfA(char *, const char *, ...);
IMPORT HDC WINAPI CreateCompatibleDC(HDC);
IMPORT HBITMAP WINAPI CreateDIBSection(HDC, const void *, UINT, void **, HANDLE, DWORD);
IMPORT HGDIOBJ WINAPI SelectObject(HDC, HGDIOBJ);
IMPORT BOOL WINAPI BitBlt(HDC, int, int, int, int, HDC, int, int, DWORD);
IMPORT BOOL WINAPI DeleteDC(HDC);
IMPORT BOOL WINAPI DeleteObject(HGDIOBJ);
IMPORT BOOL WINAPI GdiFlush(void);
typedef long (__stdcall *WNDPROC)(HWND, UINT, WPARAM, LPARAM);
typedef struct { UINT style; WNDPROC proc; int class_extra, window_extra; HANDLE instance, icon, cursor, background;
                 const char *menu, *name; } WNDCLASSA;
typedef struct { HWND window; UINT message; WPARAM w; LPARAM l; DWORD time; POINT point; } MSG;
IMPORT HANDLE WINAPI GetModuleHandleA(const char *);
IMPORT WORD WINAPI RegisterClassA(const WNDCLASSA *);
IMPORT HWND WINAPI CreateWindowExA(DWORD, const char *, const char *, DWORD, int, int, int, int, HWND, HANDLE,
                                   HANDLE, void *);
IMPORT long WINAPI DefWindowProcA(HWND, UINT, WPARAM, LPARAM);
IMPORT BOOL WINAPI ShowWindow(HWND, int);
IMPORT BOOL WINAPI PeekMessageA(MSG *, HWND, UINT, UINT, UINT);
IMPORT BOOL WINAPI TranslateMessage(const MSG *);
IMPORT long WINAPI DispatchMessageA(const MSG *);
IMPORT HGDIOBJ WINAPI CreateSolidBrush(DWORD);
IMPORT int WINAPI FillRect(HDC, const RECT *, HGDIOBJ);

typedef struct { LONG dx, dy; DWORD mouseData, dwFlags, time; unsigned long dwExtraInfo; } MOUSEINPUT;
typedef struct { WORD wVk, wScan; DWORD dwFlags, time; unsigned long dwExtraInfo; } KEYBDINPUT;
typedef struct { DWORD type; union { MOUSEINPUT mi; KEYBDINPUT ki; } u; } INPUT;

#define INPUT_MOUSE 0
#define INPUT_KEYBOARD 1
#define MOUSEEVENTF_LEFTDOWN 0x0002
#define MOUSEEVENTF_LEFTUP 0x0004
#define MOUSEEVENTF_RIGHTDOWN 0x0008
#define MOUSEEVENTF_RIGHTUP 0x0010
#define KEYEVENTF_KEYUP 0x0002
#define KEYEVENTF_UNICODE 0x0004
#define WM_MOUSEMOVE 0x0200
#define WM_LBUTTONDOWN 0x0201
#define WM_LBUTTONUP 0x0202
#define WM_CHAR 0x0102
#define SRCCOPY 0x00CC0020

void *memset(void *target, int value, unsigned count) {
    unsigned char *bytes = target;
    while (count--) *bytes++ = (unsigned char)value;
    return target;
}

void *memcpy(void *target, const void *source, unsigned count) {
    unsigned char *to = target;
    const unsigned char *from = source;
    while (count--) *to++ = *from++;
    return target;
}

static HANDLE input_handle, output_handle;
static char input_buffer[4096];
static DWORD input_length, input_offset;
static char line[4096];
static char reply[1024];

static void say(const char *text) {
    DWORD written, length = 0;
    while (text[length]) length++;
    WriteFile(output_handle, text, length, &written, 0);
}

static int read_line(void) {
    int length = 0;
    for (;;) {
        if (input_offset == input_length) {
            if (!ReadFile(input_handle, input_buffer, sizeof input_buffer, &input_length, 0) || !input_length)
                return length ? length : -1;
            input_offset = 0;
        }
        char c = input_buffer[input_offset++];
        if (c == '\n') break;
        if (c != '\r' && length < (int)sizeof line - 1) line[length++] = c;
    }
    line[length] = 0;
    return length;
}

static char *cursor;

static char *word(void) {
    while (*cursor == ' ') cursor++;
    char *start = cursor;
    while (*cursor && *cursor != ' ') cursor++;
    if (*cursor) *cursor++ = 0;
    return start;
}

static char *rest(void) {
    while (*cursor == ' ') cursor++;
    return cursor;
}

static int same(const char *a, const char *b) {
    while (*a && *a == *b) a++, b++;
    return *a == *b;
}

static long number(const char *text) {
    long value = 0, sign = 1, base = 10;
    if (*text == '-') sign = -1, text++;
    if (text[0] == '0' && (text[1] == 'x' || text[1] == 'X')) base = 16, text += 2;
    for (;; text++) {
        int digit;
        if (*text >= '0' && *text <= '9') digit = *text - '0';
        else if (base == 16 && *text >= 'a' && *text <= 'f') digit = *text - 'a' + 10;
        else if (base == 16 && *text >= 'A' && *text <= 'F') digit = *text - 'A' + 10;
        else break;
        value = value * base + digit;
    }
    return sign * value;
}

static BOOL WINAPI list_window(HWND window, LPARAM unused) {
    char name[256], title[256];
    RECT box;
    DWORD pid = 0;
    (void)unused;
    name[0] = title[0] = 0;
    GetClassNameA(window, name, sizeof name);
    GetWindowTextA(window, title, sizeof title);
    GetWindowRect(window, &box);
    GetWindowThreadProcessId(window, &pid);
    wsprintfA(reply, "W 0x%x %u %d %d %d %d %d %s|%s\n", (UINT)window, (UINT)pid, IsWindowVisible(window) ? 1 : 0,
              (int)box.left, (int)box.top, (int)(box.right - box.left), (int)(box.bottom - box.top), name, title);
    say(reply);
    return 1;
}

static void send_mouse(DWORD flags) {
    INPUT event;
    memset(&event, 0, sizeof event);
    event.type = INPUT_MOUSE;
    event.u.mi.dwFlags = flags;
    SendInput(1, &event, sizeof event);
}

static void send_key(WORD vk, WORD scan, DWORD flags) {
    INPUT event;
    memset(&event, 0, sizeof event);
    event.type = INPUT_KEYBOARD;
    event.u.ki.wVk = vk;
    event.u.ki.wScan = scan;
    event.u.ki.dwFlags = flags;
    SendInput(1, &event, sizeof event);
}

static int write_bmp(const char *path, const void *pixels, int width, int height) {
    BYTE header[54];
    DWORD size = (DWORD)width * (DWORD)height * 4, written;
    HANDLE file = CreateFileA(path, 0x40000000, 0, 0, 2, 0x80, 0);
    if (file == (HANDLE)-1) return 0;
    memset(header, 0, sizeof header);
    header[0] = 'B'; header[1] = 'M';
    *(DWORD *)(header + 2) = 54 + size;
    *(DWORD *)(header + 10) = 54;
    *(DWORD *)(header + 14) = 40;
    *(LONG *)(header + 18) = width;
    *(LONG *)(header + 22) = -height;   /* top-down rows */
    *(WORD *)(header + 26) = 1;
    *(WORD *)(header + 28) = 32;
    *(DWORD *)(header + 34) = size;
    BOOL ok = WriteFile(file, header, sizeof header, &written, 0) && WriteFile(file, pixels, size, &written, 0);
    CloseHandle(file);
    return ok;
}

static void capture(HWND window, const char *path, int through_print) {
    RECT client;
    BYTE info[44];
    void *pixels = 0;
    if (!window) {   /* the whole screen, through the desktop's DC */
        client.left = client.top = 0;
        client.right = GetSystemMetrics(0);
        client.bottom = GetSystemMetrics(1);
    } else if (!GetClientRect(window, &client) || client.right <= 0 || client.bottom <= 0) {
        say("err no client area\n");
        return;
    }
    int width = client.right, height = client.bottom;
    memset(info, 0, sizeof info);
    *(DWORD *)(info + 0) = 40;
    *(LONG *)(info + 4) = width;
    *(LONG *)(info + 8) = -height;
    *(WORD *)(info + 12) = 1;
    *(WORD *)(info + 14) = 32;
    HDC screen = GetDC(window);
    HDC memory = CreateCompatibleDC(screen);
    HBITMAP bitmap = CreateDIBSection(screen, info, 0, &pixels, 0, 0);
    HGDIOBJ old = SelectObject(memory, bitmap);
    BOOL copied = through_print ? PrintWindow(window, memory, 1) : BitBlt(memory, 0, 0, width, height, screen, 0, 0, SRCCOPY);
    GdiFlush();
    int saved = copied && pixels && write_bmp(path, pixels, width, height);
    SelectObject(memory, old);
    DeleteObject(bitmap);
    DeleteDC(memory);
    ReleaseDC(window, screen);
    if (saved) wsprintfA(reply, "ok %d %d\n", width, height);
    else wsprintfA(reply, "err capture failed (copied %d, error %u)\n", copied, (UINT)GetLastError());
    say(reply);
}

static void pump(DWORD milliseconds) {
    MSG message;
    for (DWORD waited = 0;; waited += 10) {
        while (PeekMessageA(&message, 0, 0, 0, 1)) {
            TranslateMessage(&message);
            DispatchMessageA(&message);
        }
        if (waited >= milliseconds) break;
        Sleep(10);
    }
}

/* A test window painted in four colored quarters: shows whether windows exist and keep their pixels. */
static void make_window(void) {
    static WNDCLASSA kind;
    static int registered;
    if (!registered) {
        kind.proc = DefWindowProcA;
        kind.instance = GetModuleHandleA(0);
        kind.name = "hotactl-test";
        registered = RegisterClassA(&kind) != 0;
    }
    HWND window = CreateWindowExA(0, "hotactl-test", "hotactl test", 0x10CF0000, 10, 10, 320, 200, 0, 0,
                                  kind.instance, 0);
    if (!window) {
        wsprintfA(reply, "err CreateWindowEx failed (error %u)\n", (UINT)GetLastError());
        say(reply);
        return;
    }
    ShowWindow(window, 5);
    pump(100);
    HDC dc = GetDC(window);
    RECT client, quarter;
    GetClientRect(window, &client);
    DWORD colors[4] = {0x0000FF, 0x00FF00, 0xFF0000, 0x00FFFF};
    for (int i = 0; i < 4; i++) {
        quarter.left = (i & 1) ? client.right / 2 : 0;
        quarter.right = (i & 1) ? client.right : client.right / 2;
        quarter.top = (i & 2) ? client.bottom / 2 : 0;
        quarter.bottom = (i & 2) ? client.bottom : client.bottom / 2;
        HGDIOBJ brush = CreateSolidBrush(colors[i]);
        FillRect(dc, &quarter, brush);
        DeleteObject(brush);
    }
    GdiFlush();
    ReleaseDC(window, dc);
    wsprintfA(reply, "ok 0x%x\n", (UINT)window);
    say(reply);
}

static void run(void) {
    cursor = line;
    char *verb = word();
    if (same(verb, "windows")) {
        EnumWindows(list_window, 0);
        say("ok\n");
    } else if (same(verb, "screen")) {
        wsprintfA(reply, "ok %d %d\n", GetSystemMetrics(0), GetSystemMetrics(1));
        say(reply);
    } else if (same(verb, "capture") || same(verb, "print")) {
        HWND window = (HWND)number(word());
        capture(window, rest(), same(verb, "print"));
    } else if (same(verb, "move") || same(verb, "click") || same(verb, "rclick") || same(verb, "down") ||
               same(verb, "up")) {
        int x = (int)number(word()), y = (int)number(word());
        SetCursorPos(x, y);
        if (same(verb, "click")) send_mouse(MOUSEEVENTF_LEFTDOWN), Sleep(20), send_mouse(MOUSEEVENTF_LEFTUP);
        if (same(verb, "rclick")) send_mouse(MOUSEEVENTF_RIGHTDOWN), Sleep(20), send_mouse(MOUSEEVENTF_RIGHTUP);
        if (same(verb, "down")) send_mouse(MOUSEEVENTF_LEFTDOWN);
        if (same(verb, "up")) send_mouse(MOUSEEVENTF_LEFTUP);
        say("ok\n");
    } else if (same(verb, "pclick")) {
        HWND window = (HWND)number(word());
        int x = (int)number(word()), y = (int)number(word());
        LPARAM where = (LPARAM)((y << 16) | (x & 0xFFFF));
        PostMessageA(window, WM_MOUSEMOVE, 0, where);
        PostMessageA(window, WM_LBUTTONDOWN, 1, where);
        PostMessageA(window, WM_LBUTTONUP, 0, where);
        say("ok\n");
    } else if (same(verb, "key") || same(verb, "keydown") || same(verb, "keyup")) {
        WORD vk = (WORD)number(word());
        if (!same(verb, "keyup")) send_key(vk, 0, 0);
        if (same(verb, "key")) Sleep(20);
        if (!same(verb, "keydown")) send_key(vk, 0, KEYEVENTF_KEYUP);
        say("ok\n");
    } else if (same(verb, "type")) {
        for (char *c = rest(); *c; c++) {
            send_key(0, (BYTE)*c, KEYEVENTF_UNICODE);
            send_key(0, (BYTE)*c, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP);
            Sleep(10);
        }
        say("ok\n");
    } else if (same(verb, "pchar")) {
        HWND window = (HWND)number(word());
        PostMessageA(window, WM_CHAR, (WPARAM)number(word()), 1);
        say("ok\n");
    } else if (same(verb, "front")) {
        wsprintfA(reply, "ok %d\n", SetForegroundWindow((HWND)number(word())));
        say(reply);
    } else if (same(verb, "foreground")) {
        wsprintfA(reply, "ok 0x%x\n", (UINT)GetForegroundWindow());
        say(reply);
    } else if (same(verb, "sleep")) {
        pump((DWORD)number(word()));
        say("ok\n");
    } else if (same(verb, "mkwin")) {
        make_window();
    } else if (same(verb, "quit")) {
        say("ok\n");
        ExitProcess(0);
    } else {
        say("err unknown command\n");
    }
}

void __cdecl hotactl_main(void) {
    input_handle = GetStdHandle((DWORD)-10);
    output_handle = GetStdHandle((DWORD)-11);
    say("ok hotactl 1\n");
    while (read_line() >= 0) {
        if (line[0]) run();
    }
    ExitProcess(0);
}
