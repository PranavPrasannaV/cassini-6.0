//! cassini.exe: an .exe entry point for GUIs that accept nothing else (Fritz, ChessBase). It runs
//! `python\python.exe -u cassini.py` from its own folder, whatever the working directory, with the GUI's stdin,
//! stdout and stderr inherited, and returns its exit code. On Windows the child goes into a job object with
//! KILL_ON_JOB_CLOSE, so a GUI that kills this process also kills Python (otherwise it would keep the GPU).
use std::env;
use std::path::PathBuf;
use std::process::{exit, Command};

#[cfg(windows)]
mod job {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;
    type Handle = *mut c_void;

    #[repr(C)]
    #[derive(Default)]
    struct BasicLimit {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }
    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        c: [u64; 6],
    }
    #[repr(C)]
    #[derive(Default)]
    struct ExtendedLimit {
        basic: BasicLimit,
        io: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x2000;
    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: i32 = 9;

    extern "system" {
        fn CreateJobObjectW(attrs: *mut c_void, name: *const u16) -> Handle;
        fn SetInformationJobObject(job: Handle, class: i32, info: *mut c_void, len: u32) -> i32;
        fn AssignProcessToJobObject(job: Handle, process: Handle) -> i32;
    }

    /// Ties the child's lifetime to this process (best effort: failures leave the child running unbound).
    pub fn bind(child: &std::process::Child) {
        unsafe {
            let j = CreateJobObjectW(std::ptr::null_mut(), std::ptr::null());
            if j.is_null() {
                return;
            }
            let mut info = ExtendedLimit::default();
            info.basic.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            SetInformationJobObject(j, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION, &mut info as *mut _ as *mut c_void,
                                    std::mem::size_of::<ExtendedLimit>() as u32);
            AssignProcessToJobObject(j, child.as_raw_handle() as Handle);
            // the job handle stays open until this process ends; then Windows closes it and kills the child
        }
    }
}

fn main() {
    let exe = env::current_exe().unwrap_or_else(|_| PathBuf::from("cassini.exe"));
    let dir = exe.parent().map(|p| p.to_path_buf()).unwrap_or_else(|| PathBuf::from("."));
    let py = if cfg!(windows) { dir.join("python").join("python.exe") } else { dir.join("python").join("bin").join("python3") };
    let script = dir.join("cassini.py");
    let mut cmd = Command::new(&py);
    cmd.arg("-u").arg("-X").arg("utf8").arg(&script).args(env::args_os().skip(1)).current_dir(&dir);
    match cmd.spawn() {
        Ok(mut child) => {
            #[cfg(windows)]
            job::bind(&child);
            let code = child.wait().map(|s| s.code().unwrap_or(1)).unwrap_or(1);
            exit(code);
        }
        Err(e) => {
            println!("info string cannot start {}: {}", py.display(), e);
            exit(1);
        }
    }
}
