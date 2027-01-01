//! Estado del equipo (RAM libre y CPU que usan otros programas) mediante la API de Windows.

/// Una medida del equipo.
#[derive(Debug, Clone, Copy)]
pub struct Load {
    pub total: u64,
    pub available: u64,
    /// Fracción de toda la CPU que están usando otros procesos desde la medida anterior.
    pub other_cpu: f32,
}

#[cfg(windows)]
mod win {
    #[repr(C)]
    #[derive(Default)]
    pub struct MemoryStatus {
        pub length: u32,
        pub load: u32,
        pub total_phys: u64,
        pub avail_phys: u64,
        pub total_page: u64,
        pub avail_page: u64,
        pub total_virtual: u64,
        pub avail_virtual: u64,
        pub avail_extended: u64,
    }

    // Los FILETIME son dos u32 (parte baja y alta): en x86 se leen directamente como u64.
    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn GlobalMemoryStatusEx(status: *mut MemoryStatus) -> i32;
        pub fn GetSystemTimes(idle: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
        pub fn GetCurrentProcess() -> isize;
        pub fn GetProcessTimes(
            process: isize,
            created: *mut u64,
            exited: *mut u64,
            kernel: *mut u64,
            user: *mut u64,
        ) -> i32;
        pub fn VirtualUnlock(address: *const u8, size: usize) -> i32;
    }
}

/// Saca del conjunto de trabajo las páginas de un archivo mapeado. Siguen en la caché de
/// Windows como memoria disponible, y vuelven solas si se leen otra vez.
pub fn release_pages(data: &[u8]) {
    #[cfg(windows)]
    // SAFETY: el rango es memoria mapeada válida. Sobre páginas no bloqueadas, `VirtualUnlock`
    // solo las retira del conjunto de trabajo (devuelve error, que aquí no importa).
    unsafe {
        win::VirtualUnlock(data.as_ptr(), data.len());
    }
    #[cfg(not(windows))]
    let _ = data;
}

/// Tiempos acumulados: (CPU total, CPU ocupada, CPU de este proceso).
fn cpu_times() -> Option<(u64, u64, u64)> {
    #[cfg(windows)]
    {
        let (mut idle, mut kernel, mut user) = (0, 0, 0);
        let (mut created, mut exited, mut own_kernel, mut own_user) = (0, 0, 0, 0);
        // SAFETY: todos los punteros apuntan a variables locales válidas.
        let ok = unsafe {
            win::GetSystemTimes(&mut idle, &mut kernel, &mut user) != 0
                && win::GetProcessTimes(
                    win::GetCurrentProcess(),
                    &mut created,
                    &mut exited,
                    &mut own_kernel,
                    &mut own_user,
                ) != 0
        };
        // El tiempo de `kernel` del sistema incluye el inactivo.
        ok.then(|| (kernel + user, kernel + user - idle, own_kernel + own_user))
    }
    #[cfg(not(windows))]
    None
}

pub fn memory() -> Option<(u64, u64)> {
    #[cfg(windows)]
    {
        let mut status = win::MemoryStatus {
            length: size_of::<win::MemoryStatus>() as u32,
            ..Default::default()
        };
        // SAFETY: `status` es válida y declara su propio tamaño.
        let ok = unsafe { win::GlobalMemoryStatusEx(&mut status) != 0 };
        ok.then_some((status.total_phys, status.avail_phys))
    }
    #[cfg(not(windows))]
    None
}

/// Bytes libres para el usuario en el disco de `dir`.
pub fn disk_free(dir: &std::path::Path) -> Option<u64> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetDiskFreeSpaceExW(dir: *const u16, free: *mut u64, total: *mut u64, all: *mut u64) -> i32;
        }
        let dir: Vec<u16> = dir.as_os_str().encode_wide().chain([0]).collect();
        let (mut free, mut total, mut all) = (0, 0, 0);
        // SAFETY: la ruta termina en cero y los punteros son variables locales.
        (unsafe { GetDiskFreeSpaceExW(dir.as_ptr(), &mut free, &mut total, &mut all) } != 0).then_some(free)
    }
    #[cfg(not(windows))]
    {
        let _ = dir;
        None
    }
}

/// Mide la carga entre una llamada y la siguiente.
#[derive(Default)]
pub struct Probe {
    last: Option<(u64, u64, u64)>,
}

impl Probe {
    /// `None` si el sistema no permite medir.
    pub fn sample(&mut self) -> Option<Load> {
        let (total, available) = memory()?;
        let now = cpu_times()?;
        let other_cpu = self.last.map_or(0.0, |last| {
            let span = now.0.saturating_sub(last.0);
            let others = now.1.saturating_sub(last.1).saturating_sub(now.2.saturating_sub(last.2));
            if span == 0 { 0.0 } else { (others as f32 / span as f32).min(1.0) }
        });
        self.last = Some(now);
        Some(Load { total, available, other_cpu })
    }
}
