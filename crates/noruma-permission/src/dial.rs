//! Which addresses a guarded client may connect to, proved with Verus
//! (`cargo verus verify -p noruma-permission`).
//!
//! Private LAN addresses stay reachable; cloud metadata, link-local, unspecified and multicast
//! addresses never are, and loopback only where the caller opens it.

#![allow(
    clippy::manual_range_contains,
    reason = "Verus has no specification for RangeInclusive::contains"
)]

use std::net::IpAddr;

use vstd::prelude::*;

verus! {

// Cloud metadata outside the link-local range: Alibaba Cloud (100.100.100.200), the Azure
// WireServer (168.63.129.16) and the AWS IMDS IPv6 endpoint (fd00:ec2::254).
const META4_ALIBABA: u32 = 0x6464_64c8;
const META4_AZURE: u32 = 0xa83f_8110;
const META6_AWS: u128 = 0xfd00_0ec2_0000_0000_0000_0000_0000_0254;

/// IPv4-mapped addresses, `::ffff:0:0/96`.
const MAPPED: u128 = 0xffff_0000_0000;
/// The RFC 6052 NAT64 prefix, `64:ff9b::/96`.
const NAT64: u128 = 0x0064_ff9b_0000_0000_0000_0000_0000_0000;

spec fn is_loop4(a: u32) -> bool {
    0x7f00_0000 <= a <= 0x7fff_ffff
}

/// Loopback, link-local, unspecified, multicast or metadata.
spec fn is_blocked4(a: u32) -> bool {
    is_loop4(a) || 0xa9fe_0000 <= a <= 0xa9fe_ffff || a == 0 || 0xe000_0000 <= a <= 0xefff_ffff || a
        == META4_ALIBABA || a == META4_AZURE
}

/// The same for IPv6, with the RFC 8215 local-use NAT64 prefix (`64:ff9b:1::/48`) as a whole.
/// It does not cover embedded IPv4 addresses, see [`blocked6`].
spec fn is_blocked6(a: u128) -> bool {
    a <= 1 || 0xfe80_0000_0000_0000_0000_0000_0000_0000 <= a
        <= 0xfebf_ffff_ffff_ffff_ffff_ffff_ffff_ffff || 0xff00_0000_0000_0000_0000_0000_0000_0000
        <= a || a == META6_AWS || 0x0064_ff9b_0001_0000_0000_0000_0000_0000 <= a
        <= 0x0064_ff9b_0001_ffff_ffff_ffff_ffff_ffff
}

fn blocked4(a: u32) -> (r: bool)
    ensures
        r == is_blocked4(a),
{
    assert(a >> 24 == 127 <==> 0x7f00_0000 <= a <= 0x7fff_ffff) by (bit_vector);
    assert(a >> 16 == 0xa9fe <==> 0xa9fe_0000 <= a <= 0xa9fe_ffff) by (bit_vector);
    assert(a >> 28 == 0xe <==> 0xe000_0000 <= a <= 0xefff_ffff) by (bit_vector);
    a >> 24 == 127 || a >> 16 == 0xa9fe || a == 0 || a >> 28 == 0xe || a == META4_ALIBABA || a
        == META4_AZURE
}

fn blocked6(a: u128) -> (r: bool)
    ensures
        is_blocked6(a) ==> r,
        // Writing an IPv4 address as IPv6 changes nothing.
        forall|v4: u32| a == MAPPED + v4 || a == NAT64 + v4 ==> r == is_blocked4(v4),
        // Nothing else is refused.
        r ==> is_blocked6(a) || exists|v4: u32|
            is_blocked4(v4) && (a == #[trigger] (MAPPED + v4) || a == NAT64 + v4),
{
    if MAPPED <= a && a - MAPPED <= 0xffff_ffff {
        let v4 = (a - MAPPED) as u32;
        assert(a == MAPPED + v4);
        return blocked4(v4);
    }
    if NAT64 <= a && a - NAT64 <= 0xffff_ffff {
        let v4 = (a - NAT64) as u32;
        assert(MAPPED + v4 >= 0 && a == NAT64 + v4);
        return blocked4(v4);
    }
    a <= 1 || (0xfe80_0000_0000_0000_0000_0000_0000_0000 <= a && a
        <= 0xfebf_ffff_ffff_ffff_ffff_ffff_ffff_ffff) || a
        >= 0xff00_0000_0000_0000_0000_0000_0000_0000 || a == META6_AWS || (
    0x0064_ff9b_0001_0000_0000_0000_0000_0000 <= a && a
        <= 0x0064_ff9b_0001_ffff_ffff_ffff_ffff_ffff)
}

fn loopback4(a: u32) -> (r: bool)
    ensures
        r == is_loop4(a),
        r ==> is_blocked4(a),
{
    0x7f00_0000 <= a && a <= 0x7fff_ffff
}

} // verus!
/// Whether `ip` is refused where nothing is opened: metadata, loopback, link-local, unspecified
/// and multicast addresses. IPv4-mapped addresses are judged as IPv4, RFC 6052 NAT64 addresses
/// (`64:ff9b::/96`) by their embedded IPv4 address, and the RFC 8215 local-use prefix
/// (`64:ff9b:1::/48`) as a whole.
#[must_use]
pub fn is_blocked(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => blocked4(v4.into()),
        IpAddr::V6(v6) => blocked6(v6.into()),
    }
}

/// Whether `ip` is a loopback address, IPv4-mapped ones included.
#[must_use]
pub fn is_loopback(ip: IpAddr) -> bool {
    match ip.to_canonical() {
        IpAddr::V4(v4) => loopback4(v4.into()),
        IpAddr::V6(v6) => v6.is_loopback(),
    }
}
