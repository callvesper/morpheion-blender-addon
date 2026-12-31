# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
bl_info = {
    "name": "morpheion-blender · 造型台",
    "author": "morpheion-blender",
    "version": (0, 0, 1),
    "blender": (4, 5, 0),
    "category": "Mesh",
    "location": "3D View > Sidebar > 造型台",
}
_active = []


def register():
    register_layout()


def register_layout(separate=None):
    from . import navigation
    from . import (
        adaptive_panel,
        bend_panel,
        brush_panel,
        burst_panel,
        drape_panel,
        transfer_panel,
        flare_panel,
        cladding_panel,
        cloth_panel,
        cohort_panel,
        contact_panel,
        grade_panel,
        groom_panel,
        allowance_panel,
        hem_panel,
        flex_panel,
        phase_panel,
        hinge_panel,
        interpose_panel,
        lock_panel,
        measure_panel,
        scan_panel,
        local_panel,
        orn_panel,
        paint_panel,
        panel,
        photo_panel,
        response_panel,
        review_panel,
        rig_panel,
        series_panel,
        stock_panel,
        surface_panel,
        topology_panel,
    )

    try:
        modules = (
            panel,
            brush_panel,
            adaptive_panel,
            surface_panel,
            series_panel,
            topology_panel,
            review_panel,
            rig_panel,
            measure_panel,
            scan_panel,
            local_panel,
            stock_panel,
            lock_panel,
            drape_panel,
            transfer_panel,
            flare_panel,
            cladding_panel,
            cloth_panel,
            bend_panel,
            flex_panel,
            phase_panel,
            hinge_panel,
            orn_panel,
            paint_panel,
            photo_panel,
            burst_panel,
            response_panel,
            contact_panel,
            interpose_panel,
            cohort_panel,
            groom_panel,
            allowance_panel,
            hem_panel,
            grade_panel,
        )
        navigation.install(modules, separate)
        for mod in modules:
            mod.register()
            _active.append(mod)
    except Exception:
        unregister()
        raise


def unregister():
    from . import navigation
    while _active:
        _active.pop().unregister()
    navigation.uninstall()
