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
// WireServer (168.63.129.16) and Oracle Cloud (192.0.0.192); over IPv6 AWS (fd00:ec2::254), the credentials of an EKS pod
// (fd00:ec2::23) and GCP (fd20:ce::254).
const META4_ALIBABA: u32 = 0x6464_64c8;
const META4_AZURE: u32 = 0xa83f_8110;
const META4_ORACLE: u32 = 0xc000_00c0;
const META6_AWS: u128 = 0xfd00_0ec2_0000_0000_0000_0000_0000_0254;
const META6_EKS: u128 = 0xfd00_0ec2_0000_0000_0000_0000_0000_0023;
const META6_GCP: u128 = 0xfd20_00ce_0000_0000_0000_0000_0000_0254;

// The /96 prefixes that carry an IPv4 address in their low 32 bits: IPv4-compatible (::/96),
// IPv4-mapped (::ffff:0:0/96), SIIT (::ffff:0:0:0/96) and NAT64 (64:ff9b::/96, RFC 6052).
const COMPAT: u128 = 0;
const MAPPED: u128 = 0xffff_0000_0000;
const SIIT: u128 = 0xffff_0000_0000_0000;
const NAT64: u128 = 0x0064_ff9b_0000_0000_0000_0000_0000_0000;

// The tunnels: 6to4 (2002::/16, IPv4 in bits 16..48) and Teredo (2001::/32, server IPv4 in bits
// 32..64, inverted client IPv4 in the low 32 bits).
const SIX_TO_FOUR: u128 = 0x2002_0000_0000_0000_0000_0000_0000_0000;
const SIX_TO_FOUR_END: u128 = 0x2002_ffff_ffff_ffff_ffff_ffff_ffff_ffff;
const TEREDO: u128 = 0x2001_0000_0000_0000_0000_0000_0000_0000;
const TEREDO_END: u128 = 0x2001_0000_ffff_ffff_ffff_ffff_ffff_ffff;

const TWO_32: u128 = 0x1_0000_0000;
const TWO_64: u128 = 0x1_0000_0000_0000_0000;
const TWO_80: u128 = 0x1_0000_0000_0000_0000_0000;

spec fn is_loop4(a: u32) -> bool {
    0x7f00_0000 <= a <= 0x7fff_ffff
}

/// Loopback, link-local, unspecified, multicast or metadata.
spec fn is_blocked4(a: u32) -> bool {
    is_loop4(a) || 0xa9fe_0000 <= a <= 0xa9fe_ffff || a == 0 || 0xe000_0000 <= a <= 0xefff_ffff || a
        == META4_ALIBABA || a == META4_AZURE || a == META4_ORACLE
}

/// The same for IPv6, with the RFC 8215 local-use NAT64 prefix (`64:ff9b:1::/48`) as a whole.
/// It does not cover the IPv4 addresses that `a` carries, see [`embeds`].
spec fn is_blocked6(a: u128) -> bool {
    a <= 1 || 0xfe80_0000_0000_0000_0000_0000_0000_0000 <= a
        <= 0xfebf_ffff_ffff_ffff_ffff_ffff_ffff_ffff || 0xff00_0000_0000_0000_0000_0000_0000_0000
        <= a || a == META6_AWS || a == META6_EKS || a == META6_GCP
        || 0x0064_ff9b_0001_0000_0000_0000_0000_0000 <= a
        <= 0x0064_ff9b_0001_ffff_ffff_ffff_ffff_ffff
}

/// `v4` is in the low 32 bits of `a`, behind the prefix `p`.
spec fn carries96(p: u128, a: u128, v4: u32) -> bool {
    p <= a <= p + 0xffff_ffff && v4 == a - p
}

/// `a` is `v4` written in one of the translation formats.
spec fn translates(a: u128, v4: u32) -> bool {
    (a > 1 && carries96(COMPAT, a, v4)) || carries96(MAPPED, a, v4) || carries96(SIIT, a, v4)
        || carries96(NAT64, a, v4)
}

/// `v4` is the 6to4 router, or the Teredo server or client, that `a` names.
spec fn tunnels(a: u128, v4: u32) -> bool {
    (SIX_TO_FOUR <= a <= SIX_TO_FOUR_END && v4 == (a - SIX_TO_FOUR) / TWO_80 as int) || (TEREDO
        <= a <= TEREDO_END && (v4 == (a - TEREDO) / TWO_64 as int || v4 == 0xffff_ffff - a
        % TWO_32))
}

/// `v4` is an IPv4 address `a` carries, in any format.
spec fn embeds(a: u128, v4: u32) -> bool {
    translates(a, v4) || tunnels(a, v4)
}

fn blocked4(a: u32) -> (r: bool)
    ensures
        r == is_blocked4(a),
{
    assert(a >> 24 == 127 <==> 0x7f00_0000 <= a <= 0x7fff_ffff) by (bit_vector);
    assert(a >> 16 == 0xa9fe <==> 0xa9fe_0000 <= a <= 0xa9fe_ffff) by (bit_vector);
    assert(a >> 28 == 0xe <==> 0xe000_0000 <= a <= 0xefff_ffff) by (bit_vector);
    a >> 24 == 127 || a >> 16 == 0xa9fe || a == 0 || a >> 28 == 0xe || a == META4_ALIBABA || a
        == META4_AZURE || a == META4_ORACLE
}

/// The IPv4 address that `a` is a translation of.
fn translated(a: u128) -> (r: Option<u32>)
    ensures
        r is Some ==> translates(a, r->0),
        forall|v4: u32| #[trigger] translates(a, v4) ==> r == Some(v4),
{
    if a <= 0xffff_ffff {
        if a > 1 {
            Some((a - COMPAT) as u32)
        } else {
            None
        }
    } else if MAPPED <= a && a - MAPPED <= 0xffff_ffff {
        Some((a - MAPPED) as u32)
    } else if SIIT <= a && a - SIIT <= 0xffff_ffff {
        Some((a - SIIT) as u32)
    } else if NAT64 <= a && a - NAT64 <= 0xffff_ffff {
        Some((a - NAT64) as u32)
    } else {
        None
    }
}

fn blocked6(a: u128) -> (r: bool)
    ensures
        // Blocked itself, or through an IPv4 address it carries; nothing else is refused.
        r <==> is_blocked6(a) || exists|v4: u32| #[trigger] embeds(a, v4) && is_blocked4(v4),
        // Writing an IPv4 address as IPv6 changes nothing.
        forall|v4: u32| #[trigger] translates(a, v4) ==> r == is_blocked4(v4),
{
    if let Some(v4) = translated(a) {
        assert(embeds(a, v4));
        return blocked4(v4);
    }
    if SIX_TO_FOUR <= a && a <= SIX_TO_FOUR_END {
        let router = ((a - SIX_TO_FOUR) / TWO_80) as u32;
        assert(embeds(a, router));
        return blocked4(router);
    }
    if TEREDO <= a && a <= TEREDO_END {
        let server = ((a - TEREDO) / TWO_64) as u32;
        let client = 0xffff_ffff - (a % TWO_32) as u32;
        assert(embeds(a, server) && embeds(a, client));
        return blocked4(server) || blocked4(client);
    }
    a <= 1 || (0xfe80_0000_0000_0000_0000_0000_0000_0000 <= a && a
        <= 0xfebf_ffff_ffff_ffff_ffff_ffff_ffff_ffff) || a
        >= 0xff00_0000_0000_0000_0000_0000_0000_0000 || a == META6_AWS || a == META6_EKS || a
        == META6_GCP || (0x0064_ff9b_0001_0000_0000_0000_0000_0000 <= a && a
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
/// and multicast addresses. An address that carries an IPv4 address (IPv4-mapped,
/// IPv4-compatible, SIIT, NAT64 `64:ff9b::/96`, 6to4, Teredo) is judged by it, and the RFC 8215
/// local-use NAT64 prefix (`64:ff9b:1::/48`) as a whole.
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
