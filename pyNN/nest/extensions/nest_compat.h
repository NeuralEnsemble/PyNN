/*
 *  nest_compat.h
 *
 *  :copyright: Copyright 2006-2026 by the PyNN team, see AUTHORS.
 *  :license: CeCILL, see LICENSE for details.
 *
 *  Smooths over differences in the NEST synapse API between NEST versions.
 *
 *  NEST 3.11 added a delay-type template parameter to nest::Connection and a
 *  synapse-id argument to check_connection(). NEST provides no numeric version
 *  macros, so we detect 3.11+ by the presence of delay_types.h, which was
 *  introduced in that release.
 */

#ifndef PYNN_NEST_COMPAT_H
#define PYNN_NEST_COMPAT_H

#include "connection.h"

#if __has_include( "delay_types.h" )
#define PYNN_NEST_CONNECTION_HAS_DELAY_TYPE 1
#endif

namespace pynn
{

#ifdef PYNN_NEST_CONNECTION_HAS_DELAY_TYPE
template < typename targetidentifierT >
using NestConnection = nest::Connection< targetidentifierT, nest::TotalDelay >;
#else
template < typename targetidentifierT >
using NestConnection = nest::Connection< targetidentifierT >;
#endif

} // namespace pynn

#endif // PYNN_NEST_COMPAT_H
