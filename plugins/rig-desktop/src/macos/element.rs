//! What another program shows, through the accessibility API.

use std::ffi::c_void;
use std::ptr::NonNull;

use objc2_application_services::{AXError, AXUIElement, AXValue, AXValueType};
use objc2_core_foundation::{
    CFArray, CFBoolean, CFRetained, CFString, CFType, CGPoint, CGRect, CGSize,
};

/// A program, a window or something in one.
pub struct Element(CFRetained<AXUIElement>);

impl Element {
    pub fn application(pid: i32) -> Self {
        // SAFETY: it takes any number; one that is no program's gives an element that answers nothing.
        Self(unsafe { AXUIElement::new_application(pid) }).patient()
    }

    /// The program in front.
    pub fn in_front() -> Option<Self> {
        // SAFETY: it takes nothing.
        let system = Self(unsafe { AXUIElement::new_system_wide() }).patient();
        system.element("AXFocusedApplication")
    }

    /// One that waits a second for a program that hangs, not six.
    fn patient(self) -> Self {
        // SAFETY: the element is valid.
        unsafe { self.0.set_messaging_timeout(1.0) };
        self
    }

    pub fn pid(&self) -> Option<i32> {
        let mut pid = 0;
        // SAFETY: it is written to while it is borrowed here.
        let told = unsafe { self.0.pid(NonNull::from(&mut pid)) };
        (told == AXError::Success).then_some(pid)
    }

    fn attribute(&self, name: &'static str) -> Option<CFRetained<CFType>> {
        let mut value: *const CFType = std::ptr::null();
        let name = CFString::from_static_str(name);
        // SAFETY: it is written to while it is borrowed here.
        let told = unsafe {
            self.0
                .copy_attribute_value(&name, NonNull::from(&mut value))
        };
        let value = NonNull::new(value.cast_mut()).filter(|_| told == AXError::Success)?;
        // SAFETY: a copied value is owned by whoever asked for it.
        Some(unsafe { CFRetained::from_raw(value) })
    }

    fn element(&self, name: &'static str) -> Option<Self> {
        let element = self.attribute(name)?.downcast::<AXUIElement>().ok()?;
        Some(Self(element))
    }

    pub fn elements(&self, name: &'static str) -> Vec<Self> {
        let array = self.attribute(name);
        let Some(Ok(array)) = array.map(|array| array.downcast::<CFArray>()) else {
            return Vec::new();
        };
        // SAFETY: arrays of the accessibility API hold objects.
        let array = unsafe { CFRetained::cast_unchecked::<CFArray<CFType>>(array) };
        let elements = array.iter().filter_map(|one| one.downcast().ok());
        elements.map(Self).collect()
    }

    pub fn text(&self, name: &'static str) -> Option<String> {
        let text = self.attribute(name)?.downcast::<CFString>().ok()?;
        Some(text.to_string())
    }

    /// Its place and size, in points.
    pub fn frame(&self) -> Option<CGRect> {
        let (mut origin, mut size) = (CGPoint::ZERO, CGSize::ZERO);
        let read = |name, kind, into: *mut c_void| {
            let value = self.attribute(name)?.downcast::<AXValue>().ok()?;
            // SAFETY: `into` has room for a value of this kind, and nothing else uses it.
            unsafe { value.value(kind, NonNull::new(into)?) }.then_some(())
        };
        read("AXPosition", AXValueType::CGPoint, (&raw mut origin).cast())?;
        read("AXSize", AXValueType::CGSize, (&raw mut size).cast())?;
        Some(CGRect { origin, size })
    }

    /// Sets a yes or no; whether it took it.
    pub fn set(&self, name: &'static str, value: bool) -> bool {
        let name = CFString::from_static_str(name);
        // SAFETY: both are valid objects.
        let told = unsafe { self.0.set_attribute_value(&name, CFBoolean::new(value)) };
        told == AXError::Success
    }

    pub fn perform(&self, action: &'static str) -> bool {
        let action = CFString::from_static_str(action);
        // SAFETY: the string is valid.
        let told = unsafe { self.0.perform_action(&action) };
        told == AXError::Success
    }
}
